"""Replay priority head-of-line stalls with identical grants and workload."""
from pathlib import Path
import json
import sys

from delivery_protocol import delivery_contract,schedule

LANES = ("pool","split","pool_delay","split_delay")
STALL_MS = 85


def lane_schedule(seed):
    for case in schedule(seed):
        key = case["mode"]
        mode = dict(zip(("inline","wal","writer","standby"),LANES))[key]
        yield dict(case,mode=mode,lanes=True)


def lane_contract(commit,run):
    return dict(delivery_contract(commit,run),modes=list(LANES),stall_ms=STALL_MS,ordinary_index=15)


if __name__=="__main__":
    fixed = lane_contract(*sys.argv[1:])
    Path("slot-seal.json").write_text(json.dumps(fixed,sort_keys=True)+"\n")
