"""Isolated CPU adapter comparison, no external tool calls."""
import json
import os
from pathlib import Path
import time

from command_reuse import Adapter,key
from holdout import schedule
from matrix_trial import run
from matrix_review import CELLS


class TimedCalls(Adapter):
    """Time actual model invocations inside the adapter's measured CPU envelope."""
    def __init__(self,mode):
        super().__init__(mode=="native",native=mode=="native")
        self.costs = []

    def __call__(self,fn,items,start):
        costs = []
        self.costs.append(costs)

        def measured(frame):
            before = time.thread_time_ns()
            output = fn(frame)
            costs.append(time.thread_time_ns()-before)
            return output
        return super().__call__(measured,items,start)


if __name__=="__main__":
    seed = int(os.environ["SEED"])
    mode = os.environ["RETRY_MODE"]
    calibrate = os.environ.get("CONTROL_PAIR")=="1"
    adapter = TimedCalls(mode) if calibrate else Adapter(mode!="direct",native=mode=="native")
    items = schedule(seed,"retry")
    start = time.monotonic_ns()
    order = CELLS if seed%2 else CELLS[::-1]
    result = run(order,items,adapter)
    result.update(seed=seed,mode=mode,events=adapter.windows,
                  begin=start,end=time.monotonic_ns(),limit=int(Path("/sys/fs/cgroup/memory.max").read_text()))
    if calibrate:
        result["model_ns"] = adapter.costs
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
