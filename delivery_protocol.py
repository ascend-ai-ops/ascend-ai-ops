"""Four matched ledger paths, one optional time-limited local continuity grant."""
import json
from pathlib import Path
import sys

from handoff_contract import MS,cases,contract

MODES = ("inline","wal","writer","standby")
ALLOWED = (32,48)
END = 640*MS


def schedule(seed):
    for i,case in enumerate(cases(seed,rounds=4)):
        shift = (case["rep"]+int(case["old"]=="revoke"))%4
        for mode in MODES[shift:]+MODES[:shift]:
            yield dict(case,mode=mode,block=i)


def delivery_contract(commit,run):
    return dict(contract(commit,run),modes=list(MODES),copies=4,
                durability="FULL",completion="after-commit",
                standby=dict(indices=list(ALLOWED),until=END,limit=2,backend="joint-torch"))


if __name__=="__main__":
    policy = delivery_contract(*sys.argv[1:])
    Path("slot-seal.json").write_text(json.dumps(policy,sort_keys=True)+"\n")
