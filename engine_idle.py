"""Pair a wall-clock wakeup with a request-triggered check across a quiet interval."""
from engine_path import AT,schedule
from engine_restart import restart_seal
from slot_protocol import MS

GAP = 180*MS
LAG = 110
PAIRS = ["decoder-replace@"+fault+"@"+approval+"@"+trigger for approval in ("wait","serve")
         for fault in ("before","after") for trigger in ("arrival","timer")]


def idle_schedule(seed,sample):
    for i,case in enumerate(schedule(seed,sample)):
        order = PAIRS[i:]+PAIRS[:i]
        if sample=="b":
            order.reverse()
        due = [v for v in case["due"] if not (AT[1]<=v<AT[1]+GAP)]
        yield dict(case,order=order,due=due)


def idle_seal(commit,run):
    return dict(restart_seal(commit,run),treatments=PAIRS,quiet_ns=GAP,approval_ms=LAG)


if __name__=="__main__":
    import json
    from pathlib import Path
    import sys
    Path("slot-seal.json").write_text(json.dumps(idle_seal(*sys.argv[1:]),sort_keys=True)+"\n")
