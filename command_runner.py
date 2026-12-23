"""Isolated CPU adapter comparison, no external tool calls."""
import json
import os
from pathlib import Path
import time

from command_reuse import Adapter
from holdout import schedule
from matrix_trial import run
from matrix_review import CELLS


if __name__=="__main__":
    seed = int(os.environ["SEED"])
    mode = os.environ["RETRY_MODE"]
    adapter = Adapter(mode=="reuse")
    items = schedule(seed,"retry")
    start = time.monotonic_ns()
    order = CELLS if seed%2 else CELLS[::-1]
    result = run(order,items,adapter)
    result.update(seed=seed,mode=mode,events=adapter.windows,
                  begin=start,end=time.monotonic_ns(),limit=int(Path("/sys/fs/cgroup/memory.max").read_text()))
    with open("results.json","w") as f:
        json.dump(result,f,separators=(",",":"))
        f.flush()
        os.fsync(f.fileno())
    Path("peak.txt").write_text(Path("/sys/fs/cgroup/memory.peak").read_text())
