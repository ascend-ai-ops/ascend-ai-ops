"""Client-side receipt journal for the two-token, four-lane CPU service."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
import json
from math import ceil
import re
import sqlite3
from threading import Lock, get_native_id
from time import monotonic_ns

from alarm_review import require, same
from pool_review import PERIOD

# One transaction can still be running while the next receipt is handed off.
MAX_OUTSTANDING = 2
USAGE_SCHEMA = "CREATE TABLE usage (seq INTEGER PRIMARY KEY, receipt TEXT, inputs INTEGER, outputs INTEGER)"


def digest(parts):
    return sha256(json.dumps(parts, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


class OnlineRoute:
    """One handoff from planning to the existing traffic thread. Never provision a new target."""

    def __init__(self, owner, service):
        self.original = service
        self.targets = {owner: service}
        self.lock = Lock()
        self.trace = None

    def install(self, decision, get):
        site = decision["site"]
        require(decision["action"] == "retain_existing_service" and decision["additional_slots"] == 0
                and site["allowed_actions"] == [decision["action"]]
                and decision["additional_slots"] <= site["spare_cpu_slots"] <= decision["reviewable_slots"]
                and decision["deployment"] == "hold" and self.trace is None, "unsupported dispatch")
        target = self.targets[decision["actor"]]
        # Do not block the traffic thread on the actor acknowledgement.
        acknowledgement = get(target.install_route.remote(decision))
        key = digest(decision)
        require(acknowledgement["actor"] == decision["actor"] and acknowledgement["decision_sha256"] == key,
                "different actor or decision")
        with self.lock:
            self.trace = dict(decision=decision, decision_sha256=key, effective_ns=monotonic_ns(), selections=[])

    def select(self, seq, due):
        with self.lock:
            route = self.trace
            if route is None or due <= route["effective_ns"]:
                return self.original, None
            target = self.targets[route["decision"]["actor"]]
            ticket = [route["decision_sha256"], route["effective_ns"], seq, due, monotonic_ns()]
            route["selections"].append(ticket)
            return target, ticket


class Meter:
    def __init__(self, path, scope, mounted=False):
        if mounted:
            from inference_store import open_writer
            self.db, self.store = open_writer(path, scope)
        else:
            self.db = sqlite3.connect(path)
            self.db.execute(USAGE_SCHEMA)
        self.scope = scope
        self.events = []
        self.writes = []
        self.synchronous = self.db.execute("PRAGMA synchronous").fetchone()[0]
        self.journal_mode = self.db.execute("PRAGMA journal_mode").fetchone()[0]

    def record(self, seq, frames):
        identity = digest([self.scope, seq, frames])
        begin = monotonic_ns()
        with self.db:
            old = self.db.execute("SELECT receipt FROM usage WHERE seq=?", (seq,)).fetchone()
            if old:
                require(old == (identity,), "conflicting inference replay")
                return "duplicate"
            require(seq == len(self.events), "out-of-order charge")
            self.db.execute("INSERT INTO usage VALUES (?,?,?,?)",
                            (seq, identity, 4*len(frames[0][5]), sum(len(f[5]) for f in frames)))
        committed = monotonic_ns()
        self.writes.append(dict(seq=seq, receipt=identity, writer=get_native_id(),
                                begin_ns=begin, committed_ns=committed))
        self.events.append(frames)
        return "charged"

    def close(self):
        try:
            seq = len(self.events)-1
            retry = self.record(seq, self.events[seq])
            bills = self.db.execute("SELECT * FROM usage ORDER BY seq").fetchall()
            return dict(scope=self.scope, events=self.events, retry=retry, bills=bills)
        finally:
            self.db.close()


class OrderedMeter:
    """Only the writer owns the SQLite connection. Submission is never a charge."""

    def __init__(self, writer, path, scope):
        self.writer = writer
        self.path = path
        self.ledger = writer.submit(Meter, path, scope, True).result()
        self.pending = deque()
        self.handoffs = []

    def confirm(self):
        require(self.pending.popleft().result() == "charged", "reused request")

    def submit(self, seq, frames, wait_ns, awake_ns):
        start = monotonic_ns()
        require(seq == len(self.handoffs), "missing or repeated submission")
        if len(self.pending) == MAX_OUTSTANDING:
            self.confirm()
        # The worker may start before submit returns. Retain both sides of that interval.
        submit = monotonic_ns()
        self.pending.append(self.writer.submit(self.ledger.record, seq, frames))
        self.handoffs.append(dict(seq=seq, wait_ns=wait_ns, awake_ns=awake_ns, start_ns=start,
                                  submit_ns=submit, submitted_ns=monotonic_ns()))

    def close(self):
        start = monotonic_ns()
        while self.pending:
            self.confirm()
        drained = monotonic_ns()
        # Preserve the duplicate probe and original SELECT, then reopen the closed file read-only.
        result = self.writer.submit(self.ledger.close).result()
        closed = monotonic_ns()
        from inference_store import read_closed
        rows, seal = read_closed(self.path, self.ledger.store["binding"])
        require(result["retry"] == "duplicate" and len(rows) == len(self.handoffs) == len(self.ledger.writes)
                and rows == result["bills"], "incomplete durable usage")
        result["persistence"] = dict(sender=get_native_id(), capacity=MAX_OUTSTANDING,
                                     store=self.ledger.store, seal=seal,
                                     synchronous=self.ledger.synchronous, journal_mode=self.ledger.journal_mode,
                                     handoffs=self.handoffs, writes=self.ledger.writes, drain_start_ns=start,
                                     drained_ns=drained, closed_ns=closed, readback_ns=monotonic_ns(),
                                     readback_sha256=digest([result["scope"], rows]))
        return result


@contextmanager
def ordered_meter(path, scope):
    with ThreadPoolExecutor(max_workers=1) as writer:
        meter = OrderedMeter(writer, path, scope)
        try:
            yield meter
            meter.result = meter.close()
        except BaseException:
            # A sender or writer failure must fail the order, even during the final drain.
            writer.submit(meter.ledger.db.close).result()
            raise
    meter.result["persistence"]["finished_ns"] = monotonic_ns()


def receive(service, seq, get, meter, ticket=None, wait=None):
    frames = []
    for part in (0, 1):
        call = service.next_token
        task = call.remote(seq, part) if ticket is None else call.remote(seq, part, ticket)
        actor, model, start, ready, tokens, correct, *proof = get(task)
        received = monotonic_ns()
        require(len(proof) == int(ticket is not None), "missing or unsolicited route receipt")
        frames.append([actor, model, start, ready, received, tokens, *proof])
    if wait is None:
        require(meter.record(seq, frames) == "charged", "reused request")
    else:
        meter.submit(seq, frames, *wait)
    return (frames[0][0], frames[0][2], frames[1][3], frames[1][4], correct)


def review(data, run):
    usage = data["inference"]
    scope = data["dispatch"]["scope"]
    n = len(data["api"])
    require(usage["scope"] == scope and scope[-1] == run and usage["retry"] == "duplicate"
            and len(usage["events"]) == len(usage["bills"]) == n and n > 0, "inference ledger")
    model = usage["events"][0][0][1]
    require(re.fullmatch("[0-9a-f]{64}", model), "model identity")
    # Independently derive the held-out actions. No PyTorch or model dependencies.
    expected = [(a,b) for a in range(4) for b in range(4) for c in range(8) if (a+b+c)%4 == 0]
    durations = {"ttft": [], "tpot": [], "request": [], "queue_to_actor": []}
    on_time = 0
    for api, frames, bill in zip(data["api"], usage["events"], usage["bills"]):
        seq, owner, due, sent, begin, end, done, matches = api
        a,b = frames
        require(a[:2] == b[:2] == [owner,model] and owner == data["owners"][0], "different actor")
        times = [sent, *a[2:5], *b[2:5]]
        require(all(type(x) is int for x in times) and all(x <= y for x,y in zip(times,times[1:]))
                and (a[2],b[3],b[4]) == (begin,end,done), "token clock")
        answers = expected[seq%8*4:seq%8*4+4]
        require(matches == 4 and same([a[5],b[5]], [list(x) for x in zip(*answers)])
                and same(bill, [seq,digest([scope,seq,frames]),16,8]), "wrong command or usage")
        durations["ttft"].append(a[4]-due)
        durations["tpot"].append(b[4]-a[4])
        durations["request"].append(done-due)
        durations["queue_to_actor"].append(begin-due)
        on_time += 4*(done-due <= PERIOD)
    def p99(values):
        return round(sorted(values)[ceil(.99*n)-1]/1e6, 6)
    return dict(model=model, batches=n, commands=4*n, input_tokens=16*n, output_tokens=8*n,
                p99_ms={k:p99(v) for k,v in durations.items()}, synthetic_deadline_ms=PERIOD/1e6,
                on_time_commands=on_time, duplicate_charge=0, scope="local-ray-client")


def review_persistence(data):
    """Join each client return to an ordered transaction and the reopened SQLite ledger."""
    usage = data["inference"]
    trace = usage.get("persistence")
    n = len(data["api"])
    require(type(trace) is dict and n > 0 and same(trace["capacity"], MAX_OUTSTANDING)
            and trace["journal_mode"] == "delete" and type(trace["synchronous"]) is int
            and trace["synchronous"] in (2, 3)
            and len(trace["handoffs"]) == len(trace["writes"]) == len(usage["bills"]) == n
            and trace["readback_sha256"] == digest([usage["scope"], usage["bills"]]),
            "missing durable usage or incomplete drain")
    writes = trace["writes"]
    writer = writes[0]["writer"]
    require(all(type(t) is int and t > 0 for t in (writer, trace["sender"])) and writer != trace["sender"],
            "usage writer not separate from sender")
    previous = data["window"][0]
    sent_before_commit = 0
    overlaps, handoffs, transactions = [], [], []
    for i, (api, hand, write, bill) in enumerate(zip(data["api"], trace["handoffs"], writes, usage["bills"])):
        wait, awake, start, submit, submitted = (hand[k] for k in (
            "wait_ns", "awake_ns", "start_ns", "submit_ns", "submitted_ns"))
        begin, committed = write["begin_ns"], write["committed_ns"]
        require(same([api[0], hand["seq"], write["seq"], bill[0], write["writer"]], [i,i,i,i,writer])
                and write["receipt"] == bill[1], "unbound or reordered usage write")
        require(all(type(t) is int for t in (wait, awake, start, submit, submitted, begin, committed))
                and previous <= wait <= awake <= api[3] and api[6] <= start <= submit <= submitted
                and submit <= begin < committed and (not i or writes[i-1]["committed_ns"] <= begin),
                "inconsistent handoff or transaction clock")
        if i >= MAX_OUTSTANDING:
            released = writes[i-MAX_OUTSTANDING]["committed_ns"]
            require(released <= submit, "unbounded usage backlog")
            overlaps.append(max(0, released-start))
        if i and api[3] < writes[i-1]["committed_ns"]:
            sent_before_commit += 1
        handoffs.append(submitted-start)
        transactions.append(committed-begin)
        previous = submitted
    tail = [trace[k] for k in ("drain_start_ns", "drained_ns", "closed_ns", "readback_ns", "finished_ns")]
    start, drained, closed, readback, finished = tail
    require(all(type(t) is int for t in tail)
            and max(previous, data["stop_ns"]) <= start <= drained <= closed <= readback <= finished
            and writes[-1]["committed_ns"] <= drained, "usage not drained before close")
    return dict(committed_batches=n, capacity=MAX_OUTSTANDING, readback_sha256=trace["readback_sha256"],
                sent_before_previous_commit=sent_before_commit,
                max_handoff_ns=max(handoffs), max_transaction_ns=max(transactions),
                capacity_overlap_batches=sum(v > 0 for v in overlaps), max_capacity_overlap_ns=max(overlaps, default=0),
                commits_after_stop=sum(w["committed_ns"] > data["stop_ns"] for w in writes),
                drain_ns=drained-start, retry_close_readback_ns=readback-drained,
                after_stop_ns=finished-data["stop_ns"], after_last_receipt_ns=finished-data["api"][-1][6])


def clock_spans(api, frames):
    """Split one audited client latency. Compute spans include actor-side waits."""
    _, _, due, sent, begin, end, done, _ = api
    a, b = frames
    spans = dict(before_send=sent-due, first_dispatch=begin-sent, first_compute=a[3]-begin,
                 first_return=a[4]-a[3], next_dispatch=b[2]-a[4], next_compute=end-b[2],
                 last_return=done-end)
    require(sum(spans.values()) == done-due and min(spans.values()) >= 0, "missing clock segment")
    return spans


def before_send(data, seq):
    """Partition sender time only. Concurrent SQLite writes can overlap it, never add them to it."""
    hands = data["inference"]["persistence"]["handoffs"]
    writes = data["inference"]["persistence"]["writes"]
    due, sent = data["api"][seq][2:4]
    prior = hands[seq-1] if seq else None
    received = data["api"][seq-1][6] if seq else due
    bounds = [received, prior["start_ns"], prior["submit_ns"], prior["submitted_ns"]] if prior else [due]*4
    bounds.extend([hands[seq]["wait_ns"], hands[seq]["awake_ns"], sent])
    names = ("previous_response", "to_handoff", "capacity_check", "submit", "to_wait", "wait_return", "to_send")
    times = [due] + [max(due, t) for t in bounds]
    parts = {name: b-a for name, a, b in zip(names, times, times[1:])}
    require(min(parts.values()) >= 0 and sum(parts.values()) == sent-due, "unclassified sender time")
    # Only the time until the oldest outstanding commit can overlap the previous capacity gate.
    overlap = 0
    if seq > MAX_OUTSTANDING:
        released = writes[seq-1-MAX_OUTSTANDING]["committed_ns"]
        overlap = max(0, released - max(due, prior["start_ns"]))
    return dict(sender_ns=parts, previous_received_by_due=received <= due if seq else None,
                previous_committed_by_due=writes[seq-1]["committed_ns"] <= due if seq else None,
                capacity_overlap_ns=overlap,
                pending_at_send=[i for i in range(max(0, seq-MAX_OUTSTANDING), seq)
                                 if writes[i]["committed_ns"] > sent])


def proposal(data, receipt, *, live=False):
    """Identify the dominant observed span per late batch, without assigning causal blame."""
    from collections import Counter
    dominant = Counter()
    slowest = None
    late = []
    for api, frames in zip(data["api"], data["inference"]["events"]):
        seq, _, due, _, _, _, done, _ = api
        if done-due <= PERIOD:
            continue
        spans = clock_spans(api, frames)
        key = max(spans, key=spans.get)
        dominant[key] += 1
        if live:
            late.append(dict(batch=seq, dominant=key, spans_ns=spans, **before_send(data, seq)))
        if slowest is None or slowest["elapsed_ns"] < done-due:
            slowest = dict(batch=seq, elapsed_ns=done-due, spans_ns=spans)
    usage = receipt["inference"]
    missed = usage["commands"]-usage["on_time_commands"]
    require(missed == 4*sum(dominant.values()), "unclassified commands")
    result = dict(late_commands=missed, dominant_late_batches=dict(dominant), slowest=slowest,
                  alarm_headroom_ms=round(250-receipt["max_alarm_ms"],6),
                  investigate=dominant.most_common(1)[0][0] if dominant else None,
                  automatic_action=False)
    if live:
        result.update(late_batches=late, cause="unverified")
    return result


def delay_review(delays, capacity):
    """Narrow a deadline veto using only audited spans. Overlap is not a cause."""
    starts, followers = [], []
    rows = delays["late_batches"]
    for row in rows:
        if row["dominant"] != "before_send":
            continue
        sender = row["sender_ns"]
        longest = max(sender, key=sender.get)
        if longest == "previous_response":
            followers.append(row["batch"])
        overlap = row["capacity_overlap_ns"]
        if longest == "capacity_check" and row["previous_received_by_due"] and overlap > 0:
            batch = row["batch"]
            require(batch > capacity and overlap <= sender["capacity_check"], "unbound capacity wait")
            # The handoff of batch i-1 waits for the commit of i-1-capacity.
            starts.append(dict(batch=batch, commit_batch=batch-1-capacity, overlap_ns=overlap,
                               residual_ns=sum(row["spans_ns"].values())-overlap))
    if starts:
        return dict(action="trace_meter_capacity_wait", starts=starts, waiting_for_previous=followers,
                    still_late_without_overlap=[s["batch"] for s in starts if s["residual_ns"] > PERIOD],
                    cause="unverified")
    return dict(action="trace_client_stage", stage=delays["investigate"],
                batches=[r["batch"] for r in rows if r["dominant"] == delays["investigate"]],
                waiting_for_previous=followers, cause="unverified")


def review_lanes(data, report):
    """Join the actor clock to independent dispatch records and the client, on one host."""
    lanes = data["lanes"]
    calls = lanes["tokens"]
    guarded = lanes["protected"]
    require(lanes["owner"] == data["owners"][0] and len(calls) == 2*len(data["api"])
            and len(guarded) == len(data["alarms"]), "incomplete lane records")
    token_tid = calls[0][2]
    guard_tid = guarded[0][1]
    require(token_tid != guard_tid and all(type(x) is int and x > 0 for x in (token_tid,guard_tid)),
            "missing independent worker threads")
    for i, row in enumerate(calls):
        seq, part = divmod(i, 2)
        frame = data["inference"]["events"][seq][part]
        require(len(frame) in (6, 7) and same(row, [seq, part, token_tid, frame[2], frame[3], *frame[6:]]),
                "token lane does not match client")
    overlap = {}
    for protected, alarm in zip(guarded, data["alarms"]):
        phase, tid, claimed, returned = protected
        events = [e for e in data["dispatch"]["events"] if e["phase"] == phase]
        claim, = [e["at"] for e in events if e["outcome"] == "claimed"]
        require(phase == alarm[0] and tid == guard_tid and claimed == claim and
                claimed <= alarm[4] <= events[-1]["at"] <= returned <= alarm[5],
                "alarm lane does not match journal")
        overlap[phase] = [r[0] for r in data["api"] if alarm[4] <= r[4] <= r[6] <= returned]
    usage = report["inference"]
    return dict(shared_actor=True, completed_while_confirming=overlap,
                overlap_observed=any(overlap.values()),
                ordinary_late=usage["commands"]-usage["on_time_commands"],
                release=False)


def batch_usage(data, rows):
    """Aggregate a subset of the independently checked bills, using original arrival times."""
    usage = data["inference"]
    actor = data["owners"][0]
    require(usage["scope"] == data["dispatch"]["scope"]
            and all(r[1] == actor and usage["bills"][r[0]][0] == r[0] for r in rows),
            "unbound inference usage")
    bills = [usage["bills"][r[0]] for r in rows]
    return dict(commands=sum(r[7] for r in rows),
                on_time=sum(r[7] for r in rows if r[6]-r[2] <= PERIOD),
                input_tokens=sum(b[2] for b in bills), output_tokens=sum(b[3] for b in bills),
                max_latency_ns=max((r[6]-r[2] for r in rows), default=None))


def review_execution(data, expected):
    """After lane and client audits, account for every arrival across the publication boundary."""
    route = data.get("routing")
    ack = data["lanes"].get("route")
    require(type(route) is dict and type(ack) is dict, "missing online decision or actor acknowledgement")
    issued = route["decision"]["issued_ns"]
    installed, effective = ack["installed_ns"], route["effective_ns"]
    require(all(type(t) is int for t in (issued, installed, effective))
            and expected["planned_ns"] < issued < installed < effective < data["stop_ns"]
            and effective - data["planning"]["readings"][-1]["at"] < 1_000_000_000,
            "late or out-of-order service decision")
    decision = dict(expected, issued_ns=issued)
    key = digest(decision)
    # Count completed second tokens at the actor, including any answer still in transit.
    completed = sum(part[1] == 1 and part[4] < installed for part in data["lanes"]["tokens"])
    require(same(route["decision"], decision) and route["decision_sha256"] == key
            and same(ack, dict(actor=expected["actor"], decision_sha256=key,
                               installed_ns=installed, completed=completed)), "unbound service decision")
    rows = [r for r in data["api"] if r[2] > effective]
    require(rows, "no new request after service decision")
    require(len(route["selections"]) == len(rows), "incomplete dispatch coverage")
    events = data["inference"]["events"]
    require(all(len(f) == 6 for pair in events[:rows[0][0]] for f in pair), "pre-decision request attributed")
    for ticket, row in zip(route["selections"], rows):
        seq, actor, due, sent, _, _, _, matches = row
        selected = ticket[-1]
        require(type(selected) is int and due <= selected <= sent and actor == expected["actor"]
                and data["inference"]["persistence"]["handoffs"][seq]["awake_ns"] <= selected
                and (not seq or data["api"][seq-1][6] <= selected)
                and same(ticket, [key, effective, seq, due, selected]), "wrong dispatch or arrival")
        for part, frame in enumerate(events[seq]):
            # Rebuild the actor's return from what the client actually received and paid for.
            proof = digest([ticket, part, actor, frame[1], frame[2], frame[3], frame[5], matches if part else None])
            require(frame[6:] == [proof], "unbound actor response")
    return dict(decision_sha256=key, actor=expected["actor"], action=decision["action"],
                issued_ns=issued, installed_ns=installed, effective_ns=effective,
                first_due_ns=rows[0][2], batches=[r[0] for r in rows],
                last_receipt_ns=rows[-1][6], **batch_usage(data, rows))


def complete_batches(rows, start, end):
    return [r[0] for r in rows if start <= r[2] < end and r[6] <= end]


def recovery_window(data, report):
    """After journal/usage audits, distinguish full client deliveries from partial overlaps."""
    events = data["dispatch"]["events"]
    start, = [e["at"] for e in events if e["phase"] == "other_free" and e["outcome"] == "completed"]
    end, = [e["at"] for e in events if e["phase"] == "other_free" and e["outcome"] == "resolved"]
    # 'at' records the operation clock, not a disk flush or process exit timestamp.
    full = complete_batches(data["api"], start, end)
    require(set(full) <= set(report["lanes"]["completed_while_confirming"]["other_free"]),
            "wrong confirmation interval")
    meets_lab = report["lab_accepted"] and report["lanes"]["ordinary_late"] == 0
    return dict(finish_to_lookup_ns=end-start, complete_batches=full,
                observed=bool(full), all_on_time=meets_lab, release=False)
