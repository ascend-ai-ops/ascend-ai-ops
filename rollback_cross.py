"""Same request stream in every cell. Rotate order, then replay in reverse."""
import json
import os
from pathlib import Path
from random import Random
import time

from dispatch_policy import Ready
from dispatch_restore import Revert,simultaneous
from matrix_review import CELLS

ARMS = ("protected","fifo","policy","method")


def design(seed):
    rng = Random(seed)
    arms,cells = list(ARMS),list(CELLS)
    rng.shuffle(arms)
    rng.shuffle(cells)
    first = [(cells[(col+row)%4],arms[(col+2*row)%4]) for row in range(4) for col in range(4)]
    return first+first[::-1]


def paired_plan(seed):
    return [(("last" if m=="joint" else m,e),a) for (m,e),a in design(seed)]


def execute(seed,decision,decoder_pair=False):
    from matrix_trial import run
    logs = []
    plan = paired_plan(seed) if decoder_pair else design(seed)

    def dispatch(items):
        arm = plan[len(logs)][1]
        logs.append([])
        if arm in ("protected","fifo"):
            return Ready(items,arm)
        return Revert(items,decision,arm,logs[-1])

    begin = time.monotonic_ns()
    r = run([cell for cell,_ in plan],simultaneous(seed),dispatcher=dispatch,thread_clock=True,
            decoder_pair=decoder_pair)
    r.update(seed=seed,begin=begin,end=time.monotonic_ns(),decision=decision,
             key=os.environ["RUN_KEY"],host=os.environ["HOST_ID"],label=os.environ["DRAW"],
             limit=int(Path("/sys/fs/cgroup/memory.max").read_text()))
    for (_,arm),w,log in zip(plan,r["runs"],logs):
        w.update(arm=arm,switches=log)
    return r


if __name__=="__main__":
    out = execute(int(os.environ["SEED"]),json.loads(os.environ["ROLLBACK"]))
    Path("cross.json").write_text(json.dumps(out,separators=(",",":")))
