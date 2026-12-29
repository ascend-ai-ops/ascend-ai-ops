"""Client-side receipt journal for the two-token, four-lane CPU service."""
from hashlib import sha256
import json
from math import ceil
import re
import sqlite3
from threading import Lock
from time import monotonic_ns

from alarm_review import require, same
from pool_review import PERIOD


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
    def __init__(self, path, scope):
        self.db = sqlite3.connect(path)
        self.scope = scope
        self.db.execute("CREATE TABLE usage (seq INTEGER PRIMARY KEY, receipt TEXT, inputs INTEGER, outputs INTEGER)")
        self.events = []

    def record(self, seq, frames):
        identity = digest([self.scope, seq, frames])
        with self.db:
            old = self.db.execute("SELECT receipt FROM usage WHERE seq=?", (seq,)).fetchone()
            if old:
                require(old == (identity,), "conflicting inference replay")
                return "duplicate"
            self.db.execute("INSERT INTO usage VALUES (?,?,?,?)",
                            (seq, identity, 4*len(frames[0][5]), sum(len(f[5]) for f in frames)))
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


def receive(service, seq, get, meter, ticket=None):
    frames = []
    for part in (0, 1):
        call = service.next_token
        task = call.remote(seq, part) if ticket is None else call.remote(seq, part, ticket)
        actor, model, start, ready, tokens, correct, *proof = get(task)
        received = monotonic_ns()
        require(len(proof) == int(ticket is not None), "missing or unsolicited route receipt")
        frames.append([actor, model, start, ready, received, tokens, *proof])
    require(meter.record(seq, frames) == "charged", "reused request")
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


def clock_spans(api, frames):
    """Split one audited client latency. Compute spans include actor-side waits."""
    _, _, due, sent, begin, end, done, _ = api
    a, b = frames
    spans = dict(before_send=sent-due, first_dispatch=begin-sent, first_compute=a[3]-begin,
                 first_return=a[4]-a[3], next_dispatch=b[2]-a[4], next_compute=end-b[2],
                 last_return=done-end)
    require(sum(spans.values()) == done-due and min(spans.values()) >= 0, "missing clock segment")
    return spans


def proposal(data, receipt):
    """Identify the dominant observed span per late batch, without assigning causal blame."""
    from collections import Counter
    dominant = Counter()
    slowest = None
    for api, frames in zip(data["api"], data["inference"]["events"]):
        seq, _, due, _, _, _, done, _ = api
        if done-due <= PERIOD:
            continue
        spans = clock_spans(api, frames)
        key = max(spans, key=spans.get)
        dominant[key] += 1
        if slowest is None or slowest["elapsed_ns"] < done-due:
            slowest = dict(batch=seq, elapsed_ns=done-due, spans_ns=spans)
    usage = receipt["inference"]
    missed = usage["commands"]-usage["on_time_commands"]
    require(missed == 4*sum(dominant.values()), "unclassified commands")
    return dict(late_commands=missed, dominant_late_batches=dict(dominant), slowest=slowest,
                alarm_headroom_ms=round(250-receipt["max_alarm_ms"],6),
                investigate=dominant.most_common(1)[0][0] if dominant else None,
                automatic_action=False)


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
