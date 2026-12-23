"""Execute a shadow canary and withdraw its roles in both orders."""
import json
import os
import time
from pathlib import Path
from dispatch_restore import Revert,simultaneous
from matrix_review import CELLS
from matrix_trial import run


if __name__=="__main__":
    seed = int(os.environ["SEED"])
    decision = json.loads(os.environ["ROLLBACK"])
    logs = []
    def queue(items):
        first = "policy" if len(logs)%2==0 else "method"
        logs.append([])
        return Revert(items,decision,first,logs[-1])
    start = time.monotonic_ns()
    r = run(CELLS,simultaneous(seed),dispatcher=queue)
    r.update(begin=start,end=time.monotonic_ns(),limit=int(Path("/sys/fs/cgroup/memory.max").read_text()),
             seed=seed,withdrawals=logs,decision=decision,key=os.environ["RUN_KEY"])
    Path("withdrawals.json").write_text(json.dumps(r,separators=(",",":")))
