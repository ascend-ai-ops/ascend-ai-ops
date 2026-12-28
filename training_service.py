"""Attribute ordinary client deliveries to audited trainer windows on one Ray host."""
from alarm_review import require
from inference_receipt import batch_usage, complete_batches
from pool_review import PERIOD


def window(order, trial, charge, metered):
    start, end = trial["begin"], trial["committed_at"]
    rows = order["api"]
    # Bill by arrival once. An earlier arrival can still be in flight here.
    arrivals = [r for r in rows if start <= r[2] < end]
    touched = [r for r in rows if r[2] < end and r[6] > start]
    result = dict(step=trial["step"], method=trial["method"], training_event=charge["event"],
                  begin_ns=start, baseline_ready_ns=trial["compared_at"], commit_ack_ns=end,
                  arrival_count=len(arrivals), carried_in=[r[0] for r in touched if r[2] < start],
                  carried_out=[r[0] for r in arrivals if r[6] > end])
    if not metered:
        return result, arrivals
    result.update(complete_batches=complete_batches(arrivals, start, end),
                  complete_commands=sum(r[7] for r in arrivals if r[6] <= end),
                  baseline_complete_count=len(complete_batches(arrivals, start, trial["compared_at"])),
                  late_batches=[r[0] for r in touched if r[6]-r[2] > PERIOD],
                  arrival_usage=batch_usage(order, arrivals))
    if trial["candidate"] is not None:
        # order_apply.prepare first prepares the full baseline. The later interval
        # includes candidate computation, verification and a source reread.
        left, right = trial["compared_at"], trial["ready"]
        overlapping = [r[0] for r in touched if r[2] < right and r[6] > left]
        result["candidate_check"] = dict(begin_ns=left, end_ns=right,
                                         overlapping_batches=overlapping,
                                         complete_batches=complete_batches(touched, left, right))
    return result, arrivals


def review(order, report, training, admission):
    """Join only verified checkpoints and commands. Preserve unmetered API clocks as such."""
    usage = report.get("inference")
    charges = {c["step"]: c for c in training["charges"]}
    require([training["tenant"], training["project"], training["run"]] == order["dispatch"]["scope"]
            and training["run"] == report["run"], "different training and service order")
    resumed_steps = [c["step"] for c in training["charges"] if c["epoch"] == admission["epoch"]]
    require([trial["step"] for trial in order["canary"]] == resumed_steps,
            "training window coverage differs from billed steps")
    previous = admission["resumed_ns"]
    windows, assigned = [], set()
    for trial in order["canary"]:
        step = trial["step"]
        charge = charges[step]
        require(previous <= trial["begin"] < trial["committed_at"] < order["states"][-1]["at"]
                and trial["owner"] == charge["owner"] == admission["owner"]
                and charge["epoch"] == admission["epoch"]
                and trial["source"] == charges[step-1]["checkpoint_sha256"]
                and trial["chosen"] == charge["checkpoint_sha256"], "unbound training interval")
        previous = trial["committed_at"]
        item, arrivals = window(order, trial, charge, usage is not None)
        windows.append(item)
        assigned.update(r[0] for r in arrivals)

    result = dict(trainer=admission["owner"], epoch=admission["epoch"], actor=order["owners"][0],
                  windows=windows)
    if usage is None:
        return dict(result, status="unmetered")
    other = [r for r in order["api"] if r[0] not in assigned]
    outside = batch_usage(order, other)
    groups = [w["arrival_usage"] for w in windows] + [outside]
    require(sum(w["arrival_count"] for w in windows) + len(other) == usage["batches"]
            and all(sum(g[key] for g in groups) == usage[key] for key in
                    ("commands", "input_tokens", "output_tokens"))
            and sum(g["on_time"] for g in groups) == usage["on_time_commands"],
            "training windows do not reconcile to the client ledger")
    if any(w["late_batches"] for w in windows):
        status = "late"
    elif not windows or not all(w["complete_batches"] for w in windows):
        status = "insufficient_overlap"
    else:
        status = "on_time"
    return dict(result, status=status, complete_commands=sum(w["complete_commands"] for w in windows),
                outside_arrivals=dict(batches=len(other), **outside))
