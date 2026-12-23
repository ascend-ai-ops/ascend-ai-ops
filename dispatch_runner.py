"""Isolated runtime receives the chosen discipline, not the proposal history."""
import json
import os
from pathlib import Path
import time

from dispatch_policy import Ready,stream
from matrix_review import CELLS
from matrix_trial import run


if __name__=="__main__":
    case,policy = os.environ["CASE"],os.environ["POLICY"]
    seed = int(os.environ["SEED"])
    order = [CELLS[i] for i in json.loads(os.environ["CELLS"])]
    start = time.monotonic_ns()
    result = run(order,stream(seed,case),dispatcher=lambda items:Ready(items,policy))
    result.update(seed=seed,case=case,policy=policy,begin=start,end=time.monotonic_ns(),
                  limit=int(Path("/sys/fs/cgroup/memory.max").read_text()))
    with open("dispatch.json","w") as f:
        json.dump(result,f,separators=(",",":"))
        f.flush()
        os.fsync(f.fileno())
    Path("peak.txt").write_text(Path("/sys/fs/cgroup/memory.peak").read_text())
