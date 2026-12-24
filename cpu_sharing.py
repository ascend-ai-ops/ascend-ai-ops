"""Measure a fixed-quota 2x2 experiment on main thread placement and learner priority."""
import json
import os
from pathlib import Path
import time

from dispatch_policy import Ready
from dispatch_restore import Revert,simultaneous
from quota_cadence import Monitor,STAT,plan

MODES = ("free","pin","nice","both")
SEQUENCE = {"A":MODES,"B":("nice","both","free","pin")}
LOWER = 12


def design(label):
    first = SEQUENCE[label]
    return first+first[::-1]


def schedule(seed,i):
    return plan(seed,0 if i<4 else 2)


def probe(pid):
    return dict(pid=pid,mask=sorted(os.sched_getaffinity(pid)),nice=os.getpriority(os.PRIO_PROCESS,pid),
                sched=list(map(int,Path(f"/proc/{pid}/schedstat").read_text().split())))


class Learner:
    def __init__(self,mode,lower=LOWER):
        self.lower = lower
        self.mode = mode
        self.configured = False

    def place(self,arm):
        if not self.configured:
            if self.mode in ("nice","both"):
                os.nice(self.lower)
            self.configured = True
        return probe(os.getpid())


class Threads(Monitor):
    def __init__(self,items):
        super().__init__(items)
        self.threads = [[] for _ in self.snapshots]

    def sample(self,window,idx,start):
        before = time.monotonic_ns()-start
        s = dict(line.split() for line in Path("/sys/fs/cgroup/cpu.stat").read_text().splitlines())
        self.threads[window].append(dict(infer=probe(os.getpid()),learn=probe(self.worker_pid)))
        after = time.monotonic_ns()-start
        self.snapshots[window].append([idx,before,after,{k:int(s[k]) for k in STAT}])


def run_trial(mode,lower,reverse,*,training_only=False,decoder_variant=None,barrier=None):
    from matrix_trial import run
    seed,trial = int(os.environ["SEED"]),int(os.environ["TRIAL"])
    decision = json.loads(os.environ["ROLLBACK"])
    original = probe(os.getpid())
    if len(original["mask"])<2:
        raise ValueError("no placement contrast")
    if mode in ("pin","both"):
        os.sched_setaffinity(0,{min(original["mask"])})
    items = [] if training_only else simultaneous(seed)
    meter,logs,arms = Threads(items),[],plan(seed,2 if reverse else 0)

    def dispatch(stream):
        arm = arms[len(logs)]
        logs.append([])
        if arm in ("protected","fifo"):
            return Ready(stream,arm)
        return Revert(stream,decision,arm,logs[-1])

    begin = time.monotonic_ns()
    r = run([(decoder_variant or "last","ort")]*4,items,dispatcher=None if training_only else dispatch,thread_clock=True,decoder_pair=True,
            meter=meter,training_probe=Learner(mode,lower),decoder_variant=decoder_variant,barrier=barrier)
    r.update(begin=begin,end=time.monotonic_ns(),trial=trial,seed=seed,decision=decision,original=original,
             mode=mode,limit=int(Path("/sys/fs/cgroup/memory.max").read_text()))
    if training_only:
        logs = [[] for _ in arms]
    for w,arm,log,stats,threads in zip(r["runs"],arms,logs,meter.snapshots,meter.threads):
        w.update(arm=arm,switches=log,stats=stats,threads=threads)
    Path("trial.json").write_text(json.dumps(r,separators=(",",":")))
    Path("peak.txt").write_text(Path("/sys/fs/cgroup/memory.peak").read_text())


if __name__=="__main__":
    trial = int(os.environ["TRIAL"])
    run_trial(design(os.environ["DRAW"])[trial],LOWER,trial>=4)
