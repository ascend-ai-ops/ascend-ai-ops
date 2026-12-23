"""One changed factor: replenish the same CPU budget every 1 or 10 ms."""
import json
import os
from pathlib import Path
from random import Random
import time

from dispatch_policy import Ready
from dispatch_restore import Revert,simultaneous
from rollback_cross import ARMS

PERIODS = {"A":[10000,1000,1000,10000],"B":[1000,10000,10000,1000]}
STAT = ("usage_usec","nr_periods","nr_throttled","throttled_usec")


def plan(seed,trial):
    arms = list(ARMS)
    Random(seed).shuffle(arms)
    return arms if trial<2 else arms[::-1]


class Monitor:
    def __init__(self,items):
        ids = {rid for _,rid,_,ret in items if ret}
        self.burst = {i for i,r in enumerate(items) if r[1] in ids}
        self.snapshots = [[] for _ in ARMS]
        self.left = [len(self.burst) for _ in ARMS]

    def sample(self,window,idx,start):
        begin = time.monotonic_ns()-start
        stat = dict(line.split() for line in Path("/sys/fs/cgroup/cpu.stat").read_text().splitlines())
        counters = {k:int(stat[k]) for k in STAT}
        self.snapshots[window].append([idx,begin,time.monotonic_ns()-start,counters])

    def before(self,window,idx,start):
        if idx in self.burst and not self.snapshots[window]:
            self.sample(window,idx,start)

    def after(self,window,idx,start):
        if idx in self.burst:
            self.left[window] -= 1
            if not self.left[window]:
                self.sample(window,idx,start)


if __name__=="__main__":
    from matrix_trial import run
    seed,trial = int(os.environ["SEED"]),int(os.environ["TRIAL"])
    decision = json.loads(os.environ["ROLLBACK"])
    items = simultaneous(seed)
    meter = Monitor(items)
    logs = []
    arms = plan(seed,trial)

    def dispatch(stream):
        arm = arms[len(logs)]
        logs.append([])
        if arm in ("protected","fifo"):
            return Ready(stream,arm)
        return Revert(stream,decision,arm,logs[-1])

    begin = time.monotonic_ns()
    r = run([("last","ort")]*4,items,dispatcher=dispatch,thread_clock=True,decoder_pair=True,meter=meter)
    r.update(begin=begin,end=time.monotonic_ns(),trial=trial,seed=seed,decision=decision,
             limit=int(Path("/sys/fs/cgroup/memory.max").read_text()))
    for w,arm,log,samples in zip(r["runs"],arms,logs,meter.snapshots):
        w.update(arm=arm,switches=log,stats=samples)
    Path("trial.json").write_text(json.dumps(r,separators=(",",":")))
    Path("peak.txt").write_text(Path("/sys/fs/cgroup/memory.peak").read_text())
