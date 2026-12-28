"""Separate the stop acknowledgement, independent service and old writer's refusal."""
from collections import Counter

from alarm_review import require
from capacity_archive import replay
from capacity_evidence import WRITES, controls
from capacity_plan import PRIORITY
from capacity_search import DEVELOPMENT
from control_wait import DELAYS, WAYS, schedules
from inference_receipt import batch_usage
from pool_review import LIMIT, PERIOD


def stop_window(order, resources, evidence):
    standby = resources["shared_pool_standby"]
    current, trial = standby["order"], standby["reference"]
    stop = order["inflight"]
    alarm = resources["fallback_dispatch"]["batches"]["other_free"]
    tools = resources["tool_review"]
    adjustment = resources["training_review"]["adjustment"]
    repair, = [r for r in resources["pending_tool_intents"] if r["request"] == "repair"]
    require(stop["run"] == current["run"] == tools["run"] == resources["source"]["run"]
            == resources["training_review"]["run"] == order["order"]["run"]
            and order["dispatch"]["scope"] == [*stop["scope"], stop["run"]]
            and current["actor"] == alarm["actor"] == order["owners"][0]
            and current["decision"] == "retain_online" and current["reserve"] is False
            and trial["status"] == "verified_cpu_development_only" and trial["release"] is False
            and trial["source"]["run"] == DEVELOPMENT[0] and trial["priority_timing"]["manual_late_at_admission"]
            and len({stop["run"].split("-")[0], DEVELOPMENT[0], WRITES[0]}) == 3,
            "unbound takeover dispatch")

    start, held, projected = stop["arrival"], stop["intake"]["durable"], stop["projection"]["durable"]
    old = stop["attempt"]
    require(stop["mode"] == evidence["method"] == "parallel" and evidence["projected_once"]
            and stop["intake"]["status"] == "held" and stop["projection"]["status"] == "applied"
            and start == alarm["arrival_ns"] < alarm["received_ns"] < held
            and alarm["received_ns"]-start == alarm["latency_ns"] == evidence["restarted_pair_ns"]
            and sum(alarm["stages_ns"].values()) == alarm["latency_ns"] == LIMIT-alarm["margin_ns"]
            and held-start == evidence["intake_ns"]
            and projected-held == evidence["projection_gap_ns"] == tools["repair"]["projection_gap_ns"]
            and held < old["start"] < stop["unlock"] < old["finish"] < projected <= current["manual_bounds_ns"][0]
            and old["owner"] == adjustment["owner"] and old["step"] == adjustment["step"]
            and old["status"] == adjustment["write_status"] == tools["repair"]["before_projection"] == "denied"
            and adjustment["original_net_units"] == 0 and repair["resend_allowed"] is False,
            "stop and protected receipt disagree")

    # Pending arrivals precede the relay. Gap and tail partition its first phase.
    pending = [r for r in order["api"] if start <= r[2] < held]
    gap = [r for r in order["api"] if held <= r[2] < projected]
    tail = [r for r in order["api"] if projected <= r[2] < current["manual_bounds_ns"][0]]
    waiting, frozen, rest = (batch_usage(order, rows) for rows in (pending, gap, tail))
    before = current["arrivals"]["before_takeover"]
    concurrent = [r for r in gap if old["start"] <= r[2] <= r[6] <= stop["unlock"]]
    require(len(concurrent) == evidence["concurrent"]
            and all(frozen[k]+rest[k] == before[k] for k in ("commands", "on_time", "input_tokens", "output_tokens")),
            "unreconciled service across the stop")

    # Hold the observed arrival and stop clocks fixed. Even zero service time after
    # acknowledgement cannot save deadlines that have already elapsed by then.
    expired = [r for r in pending if r[2]+PERIOD < held]
    bound = dict(expired_batches=[r[0] for r in expired], commands=sum(r[7] for r in expired),
                 protected_requests=len(alarm["request_ids"]) if start+LIMIT < held else 0,
                 minimum_alarm_overrun_ns=max(0, held-start-LIMIT))
    met = (alarm["margin_ns"] >= 0 and waiting["on_time"] == waiting["commands"]
           and frozen["on_time"] == frozen["commands"])
    return dict(run=stop["run"], actor=current["actor"], decision="retain_parallel" if met else "hold",
                arrival_ns=start, hold_durable_ns=held, project_frozen_ns=projected,
                intake_ns=held-start, alarm_receipt_ns=alarm["latency_ns"],
                alarm_confirmation_ns=alarm["stages_ns"]["receipt"], protected_requests=len(alarm["request_ids"]),
                pending_commands=waiting["commands"], completed_before_hold=sum(r[7] for r in pending if r[6] <= held),
                if_dispatch_waited_for_hold=bound, projection_gap_ns=projected-held,
                gap_commands=frozen["commands"], completed_during_old_write_wait=sum(r[7] for r in concurrent),
                old_step=old["step"], old_write=old["status"], old_attempt_net_units=adjustment["original_net_units"],
                old_tool_submission=tools["repair"]["before_projection"], resend_allowed=repair["resend_allowed"],
                change_authorized=False)


def dispatch_counts(row, due, secondary):
    """Count actual sends. The controller observes the close after the writer returns."""
    marks = row["marks"]
    cut, closed, drain = (marks[k] for k in ("cut", "released", "drain"))
    require(cut < closed < drain < row["service"]["denied"] < marks["returned"]
            and row["leases"] == [["previous", 1, "released"]], "unconfirmed close or new lease")
    counts = Counter(denied=1)
    for offset, (sent, actor, _, done, _) in zip(due, row["calls"]):
        if not cut <= sent < marks["returned"]:
            continue
        if actor == secondary:
            require(row["arm"] == "serve" and sent < drain, "shared actor used outside service window")
        if sent >= drain:
            continue
        counts["sent"] += 1
        counts["secondary"] += actor == secondary
        if sent >= closed:
            counts["after_close_before_notice"] += 1
            continue
        arrived = row["start"]+offset
        counts["sent_before_close"] += 1
        counts["due_before_signal"] += arrived < cut
        counts["completed_before_close"] += done < closed
        counts["new_and_completed"] += cut <= arrived and done < closed
    counts["windows_with_new_completions"] = int(counts["new_and_completed"] > 0)
    return counts


def compare(data):
    """Pair the exact priority arrivals and retain the independent host/delay vetoes."""
    audited = controls(data)
    report = data["review"]
    require(report["release"] is False, "unexpected trial release")
    counts = {way: Counter() for way in WAYS}
    paired = Counter()
    for site in ("a", "b"):
        raw = data[site]
        secondary = raw["workers"][1][0]
        for case, window in zip(schedules(raw["seed"], site), raw["cases"]):
            rows = {r["arm"]: r for r in window["series"]}
            for way in WAYS:
                counts[way].update(dispatch_counts(rows[way], case["due"], secondary))
            for i in range(0, len(case["due"]), 16):
                offset = case["due"][i]
                late = {way: r["calls"][i][3]-r["start"]-offset > PRIORITY for way, r in rows.items()}
                if late["inline"]:
                    base = rows["inline"]
                    closed = base["marks"]["released"]
                    arrival = base["start"]+offset
                    paired["inline_late"] += 1
                    paired["expired_by_close"] += arrival+PRIORITY < closed
                    paired["late_at_admission"] += arrival+PRIORITY < base["admissions"][i]
                    paired["on_time_in_both_background_modes"] += not late["offload"] and not late["serve"]
    totals = {}
    for way, count in counts.items():
        stats = audited["all"][way]
        require(count["sent"] == stats["concurrent"] == count["sent_before_close"]+count["after_close_before_notice"]
                and count["denied"] == stats["windows"] and stats["updates"] == 0,
                "unreconciled dispatch or takeover")
        totals[way] = {k: stats[k] for k in ("windows", "batches", "priority", "miss", "urgent_miss", "updates", "billed")}
        totals[way].update({k: count[k] for k in ("denied", "sent", "secondary", "after_close_before_notice",
                                                 "sent_before_close", "due_before_signal", "completed_before_close",
                                                 "new_and_completed", "windows_with_new_completions")})
    require(paired["inline_late"] == totals["inline"]["urgent_miss"], "missing matched priority request")
    delays = {str(d): {w: audited[str(d)][w]["urgent_miss"] for w in WAYS} for d in DELAYS}
    primary = totals["offload"]
    prefer = (not report["losses"]["offload"] and not primary["secondary"] and primary["new_and_completed"]
              and not primary["miss"] and not primary["urgent_miss"] and paired["inline_late"] > 0)
    return dict(status="verified_isolated_cpu_replay", totals=totals, priority_misses_by_delay_ms=delays,
                matched_priority=dict(paired), regressions=report["losses"],
                review_candidate="offload" if prefer else None, release=False)


def review(order, resources, evidence):
    current = stop_window(order, resources, evidence)
    number, revision, digest = WRITES
    reference = dict(source=dict(run=number, revision=revision, sha256=digest), release=False)
    try:
        reference.update(compare(replay(*WRITES)))
    except (FileNotFoundError, ValueError) as error:
        reference.update(status="unverified", reason="missing" if isinstance(error, FileNotFoundError) else str(error))
        action = "verify_takeover_dispatch_archive"
    else:
        alarm = resources["fallback_dispatch"]["batches"]["other_free"]
        if current["decision"] == "hold":
            action = "review_service_continuity"
        elif (reference["review_candidate"] and "lookup" in alarm
              and current["alarm_confirmation_ns"] > alarm["stages_ns"]["execution"]):
            action = "review_receipt_contention"
        else:
            action = "await_site_receipts"
    return dict(order=current, reference=reference, next_action=action)
