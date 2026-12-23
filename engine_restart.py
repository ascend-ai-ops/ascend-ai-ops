"""Matched no-journal, durable, before-commit and after-commit return paths."""
from engine_path import schedule,seal
from slot_protocol import sha

FAULTS = ("direct","none","before","after")
TREATMENTS = [m+"-replace@"+f for m in ("decoder","joint") for f in FAULTS]


def restart_seal(commit,run):
    return dict(seal(commit,run),treatments=TREATMENTS,
                authority="local-sqlite",fault_epoch=1,release=False)


def restart_schedule(seed,sample):
    for i,case in enumerate(schedule(seed,sample)):
        order = TREATMENTS[i:]+TREATMENTS[:i]
        if sample=="b":
            order.reverse()
        yield dict(case,order=order)


def scope(fixed,sample,seed,generation,label):
    return sha([sha(fixed),sample,seed,generation,label])


if __name__=="__main__":
    import sys
    from pathlib import Path
    import json
    fixed = restart_seal(*sys.argv[1:])
    Path("slot-seal.json").write_text(json.dumps(fixed,sort_keys=True)+"\n")
    print(sha(fixed))
