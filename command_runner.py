"""Isolated CPU adapter comparison, no external tool calls."""
import json
import os
from pathlib import Path
import time

from command_reuse import Adapter,key
from holdout import schedule
from matrix_trial import run
from matrix_review import CELLS


if __name__=="__main__":
    seed = int(os.environ["SEED"])
    mode = os.environ["RETRY_MODE"]
    adapter = Adapter(mode!="direct",native=mode=="native")
    items = schedule(seed,"retry")
    start = time.monotonic_ns()
    order = CELLS if seed%2 else CELLS[::-1]
    result = run(order,items,adapter)
    result.update(seed=seed,mode=mode,events=adapter.windows,
                  begin=start,end=time.monotonic_ns(),limit=int(Path("/sys/fs/cgroup/memory.max").read_text()))
    # Time just the key construction on the same 16 x 4 int64 shape.
    import numpy as np
    frame = np.asarray(result["rows"][:16],dtype=np.int64)
    probe = []
    for native in (False,True,True,False):
        for _ in range(100):
            key(frame,0,native)
        begin = time.thread_time_ns()
        for _ in range(4000):
            key(frame,0,native)
        probe.append([native,4000,time.thread_time_ns()-begin])
    result["probe"] = probe
    with open("results.json","w") as f:
        json.dump(result,f,separators=(",",":"))
        f.flush()
        os.fsync(f.fileno())
    Path("peak.txt").write_text(Path("/sys/fs/cgroup/memory.peak").read_text())
