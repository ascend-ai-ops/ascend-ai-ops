"""Replay immutable observations only until an alternate controller would stop the run."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

from journey_budget import Controller, Stop
from journey_review import audit

BUDGET_RUN = "51314060582"
BUDGET_REVISION = "107120ab0d6d994e49b1f7c6fcb81325e0821da8"
BUDGET_SHA256 = "6b2014dd0217019be1670b80b506dbcff78910abbe115d91802b45e1e08abe4f"


def evidence():
    raw = Path(__file__).with_name("examples").joinpath(f"journey-{BUDGET_RUN}.json").read_bytes()
    if sha256(raw).hexdigest()!=BUDGET_SHA256:
        raise ValueError("changed order")
    d = json.loads(raw)
    audit(d,BUDGET_REVISION,BUDGET_RUN)
    return d["journey"]


def replay_window(controller, flow, attempt, epoch, *, omit_duplicate=False):
    """Only expose this request's endpoint records to the controller."""
    step = attempt["step"]
    first = attempt["first"]
    # This archive records observation times, not the preceding admission tick.
    controller.admit(flow["lines"][step-1], epoch, first["allowed"], first["start"]-1)
    side = first["decision"]["route"]
    subset = dict(trace=[], grants=[])
    if side:
        log = flow["endpoints"][step-1]["logs"][side]
        for key in subset:
            subset[key] = [r for r in log[key] if r[0] == first["seq"]]
    if omit_duplicate:
        subset["trace"] = [r for r in subset["trace"] if r[1] != "duplicate"]
    controller.finish(attempt, subset, flow["prefix"])
    return subset


def compare(flow,*,extra=None,windows=8,restore_retries=1,stale=False,lost=False):
    controller = Controller(flow["lines"],flow["start"],extra=extra,
                            windows=windows,restore_retries=restore_retries)
    reason = None
    try:
        for attempt,decision in zip(flow["attempts"],flow["budget"]["decisions"]):
            epoch = decision["epoch"]
            if stale and decision["seq"]==15:
                epoch = 3
            replay_window(controller,flow,attempt,epoch,omit_duplicate=lost and decision["seq"]==5)
        controller.retry_restore(flow["orders"],flow["first_restore"])
    except Stop as exc:
        reason = str(exc)
    return dict(verified_copies=controller.index,debited=controller.cap-controller.balance,
                payload=sum(x["observed_bytes"] for x in controller.history),
                retry_allowed=reason is None,stop=reason)


def study():
    flow = evidence()
    size = flow["lines"][1]["size"]
    cases = dict(observed={},no_extra=dict(extra=0),below=dict(extra=size-1),
                 shorter=dict(windows=7),stale=dict(stale=True),lost=dict(lost=True),
                 no_restore=dict(restore_retries=0))
    return {name:compare(deepcopy(flow),**options) for name,options in cases.items()}


if __name__=="__main__":
    print(json.dumps(study(),indent=2))
