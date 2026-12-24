"""Run fresh model replicas and verified policy updates on a shared warm Ray actor."""
from copy import deepcopy
import json
import os
from pathlib import Path
import secrets
import time

import ray
import torch

from cpu_sequence import SequencePolicy, prompts, score, fingerprint
from lease_worker import initial, train
from slot_queue import Queue
from slot_protocol import bounded_first, design, MS, SPAN, SLO, sha

clock = time.monotonic_ns


class WorkerCore:
    def __init__(self,role):
        self.role = role
        self.policy = initial()
        self.state = self.policy.checkpoint()
        self.rows = prompts(True).repeat(2,1)
        self.model = self.policy.model if role=="online" else None
        self.serial = 0
        for _ in range(12):
            self.policy.model.generate(self.rows,greedy=True)
        warm = deepcopy(self.policy)
        train(warm)

    def pulse(self,challenge):
        return [challenge,os.getpid(),self.role]

    def identity(self):
        return [os.getpid(),self.role,self.policy.evaluate()]

    def open(self,serial):
        begin = clock()
        if self.model is not None or self.role!="shared":
            raise ValueError("occupied replica")
        new = SequencePolicy()
        digest = new.install(self.state)
        self.model = new.model
        self.serial = serial
        self.model.generate(self.rows,greedy=True)
        return [serial,begin,clock(),digest]

    def infer(self,i):
        begin = clock()
        values = self.rows.roll(i%32,0)
        correct = int(score(values,self.model.generate(values,greedy=True)).sum())
        return [self.serial,begin,clock(),correct]

    @ray.method(num_returns=2)
    def merge(self,i,j):
        begin = clock()
        values = torch.cat([self.rows.roll(index%32,0) for index in (i,j)])
        correct = score(values,self.model.generate(values,greedy=True))
        first,second = [int(x.sum()) for x in correct.chunk(2)]
        end = clock()
        return [self.serial,begin,end,first],[self.serial,begin,end,second]

    def idle(self):
        return [clock(),self.model is None]

    def close(self):
        if not self.model:
            raise ValueError("nothing to drain")
        self.model = None
        return clock()

    def resume(self):
        if self.model is not None:
            raise ValueError("training overlapped a live copy")
        start = clock()
        current = deepcopy(self.policy)
        initial_digest = fingerprint(current.model)
        steps = []
        for _ in range(SLO["updates"]):
            train(current)
            steps.append([current.version,clock()])
        result = current.evaluate()
        return dict(start=start,initial=initial_digest,steps=steps,result=result,end=clock())


Worker = ray.remote(num_cpus=1,max_restarts=0,max_task_retries=0)(WorkerCore)


def get(ref):
    return ray.get(ref,timeout=45)


def ready(ref):
    return bool(ray.wait([ref],timeout=0)[0])


def window(case,arm,online,shared,bounded,prioritize=True,merge=True,router=None):
    slots,observations = [],[]
    submit = (online.infer.remote,shared.infer.remote,online.merge.remote)
    if router is not None:
        submit = router.single,router.replica,router.pair
    queue = Queue(len(case["due"]),bounded,clock,ready,submit[0],submit[1],
                  submit[2] if merge else None,prioritize)
    begin = clock()+25*MS
    due = begin+case["arrival"]
    stop = begin+SPAN
    forecast = case["notice"]
    first = arm=="snapshot" or (arm=="yield" and forecast>=350*MS)
    cutoff = begin+(900*MS if arm=="snapshot" else forecast-100*MS)
    def activate(serial):
        item = dict(sent=clock(),serial=serial)
        item["ref"] = shared.open.remote(serial)
        slots.append(item)
    def drain():
        item = slots[-1]
        item["close"] = clock()
        item["drained"] = shared.close.remote()
    def active():
        return bool(slots and "close" not in slots[-1])
    def sleep_until(t):
        while queue.waiting() and clock()<t:
            queue.pump()
            if queue.waiting():
                time.sleep(min(.00035,max(0,(t-clock())/1e9)))
        if t>clock():
            time.sleep(max(0,(t-clock())/1e9))
    sleep_until(begin)
    if first:
        activate(1)
    train_job = pending = None
    sent = None
    for i,offset in enumerate(case["due"]):
        planned = begin+offset
        if router is not None and router.timer and router.epoch==1:
            # Wake independently of the next request. Do not spin through an idle gap.
            for deadline in router.thresholds[router.epoch:]:
                if deadline>offset:
                    break
                sleep_until(begin+deadline)
                router.tick(i,deadline)
        sleep_until(planned)
        if router is not None:
            router.tick(i,offset)
        now = clock()
        if active() and slots[-1]["serial"]==1 and (now>=cutoff or (arm=="yield" and now>=due)):
            drain()
        if train_job is None and now>=due and not active():
            sent = clock()
            train_job = shared.resume.remote()
        if train_job is not None and arm!="reuse" and not active() and len(observations)<2:
            if pending is not None and ready(pending):
                observations.append(get(pending))
                pending = None
                if len(observations)==2 and clock()<stop-250*MS:
                    activate(2)
            if pending is None and len(observations)<2 and (not observations or
                    clock()>=observations[0][0]+100*MS):
                # Calls to a serial actor wait for all preceding work, including training.
                pending = shared.idle.remote()
        if active() and "available" not in slots[-1] and ready(slots[-1]["ref"]):
            slots[-1]["available"] = clock()
        extra = active() and "available" in slots[-1] and i%2==1
        queue.admit(i,extra)
    sleep_until(stop)
    if active():
        drain()
    if train_job is None:
        sent = clock()
        train_job = shared.resume.remote()
    while queue.waiting():
        queue.pump()
        if queue.waiting():
            time.sleep(.00035)
    work = queue.work
    training = get(train_job)
    if pending is not None:
        observations.append(get(pending))
    for item in slots:
        item["launch"] = get(item.pop("ref"))
        item["drained"] = get(item["drained"])
    values = get([r for _,r in work])
    calls = [[send]+v for (send,_),v in zip(work,values)]
    row = dict(arm=arm,begin=begin,finish=clock(),train_sent=sent,training=training,
                slots=slots,observations=observations,calls=calls)
    if bounded:
        row["merge_limit"] = 2 if merge else 1
        row["admissions"] = queue.admissions
    return row


def experiment(seal,sample):
    seed = secrets.randbits(48)
    online,shared = Worker.remote("online"),Worker.remote("shared")
    actors = get([online.identity.remote(),shared.identity.remote()])
    remaining = ray.available_resources().get("CPU",0)
    rows,priority_rows = [],[]
    for case in design(seed,sample):
        pair = {False:[],True:[]}
        for arm in case["order"]:
            first = bounded_first(arm,case,sample)
            for mode in (first,not first):
                pair[mode].append(window(case,arm,online,shared,mode))
        rows.append(dict(input=sha(case),trials=pair[False]))
        priority_rows.append(dict(input=sha(case),trials=pair[True]))
    if seal.pop("merge_limit")!=2:
        raise ValueError("batch policy")
    fixed = seal.pop("fixed")
    return dict(seal=sha(seal),plans=sha(fixed),sample=sample,seed=seed,workers=actors,
                rows=rows,priority_rows=priority_rows,release=False,remaining=remaining,
                quota=Path("/sys/fs/cgroup/cpu.max").read_text().strip(),
                runtime=[torch.__version__,ray.__version__])


if __name__=="__main__":
    ray.init(num_cpus=3,include_dashboard=False,object_store_memory=128*1024**2)
    try:
        report = experiment(json.loads(Path("/seal.json").read_bytes()),os.environ["SAMPLE"])
        Path("/tmp/result.json").write_text(json.dumps(report,separators=(",",":")))
    finally:
        ray.shutdown()
