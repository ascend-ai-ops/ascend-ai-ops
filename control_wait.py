"""A synthetic second database writer delays a project takeover, never a model call."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from random import Random
import sqlite3
from threading import Event
from time import monotonic_ns as now,sleep

from alarm_review import require
from assistant_drill import Desk
from capacity_plan import MS,SPAN
from lease_ledger import Ledger,SCOPE

WAYS = ["inline","offload","serve"]
DELAYS = [0,40,97,153]


def schedules(seed,site):
    rng = Random(seed)
    for block in range(2):
        for i,delay in enumerate(DELAYS):
            t = 0
            offsets = []
            while t<SPAN:
                offsets.append(t)
                t += (rng.randint(1250,1850) if 530*MS<=t<1350*MS else rng.randint(7500,11000))*1000
            pivot = (i+int(site=="b"))%3
            order = WAYS[pivot:]+WAYS[:pivot]
            yield dict(load="manual",due=offsets,cut=rng.randint(950,1070)*MS,manual=True,delay=delay,
                       order=order[::-1] if block else order)


class Writer:
    """Connections stay on their owner threads. Only the controller owns the old token."""
    def __init__(self,root,token,delay):
        self.root,self.token,self.delay = root,token,delay
        self.start = Event()
        self.pool = ThreadPoolExecutor(max_workers=2)
        self.ready = Event()
        self.blocker = self.pool.submit(self.hold)
        if not self.ready.wait(10):
            raise TimeoutError("control writer did not start")

    def hold(self):
        with closing(sqlite3.connect(Path(self.root)/"control.db")) as db:
            if self.delay:
                db.execute("BEGIN IMMEDIATE")
            self.ready.set()
            if not self.start.wait(10):
                raise TimeoutError("no handover")
            begin = now()
            if self.delay:
                sleep(self.delay/1000)
                db.commit()
            return [begin,now()]

    def commit(self):
        # Same code path in all arms. Desk connects inside the delegated thread.
        self.start.set()
        with closing(Desk(self.root)) as desk:
            desk.change(SCOPE,"v2",mode="manual")
            Ledger(desk).close(self.token,"previous")
        released = now()
        interval = self.blocker.result(timeout=10)
        return released,interval

    def close(self):
        self.start.set()
        self.pool.shutdown(wait=True)


def check(row,case):
    mark = row["marks"]
    start,end = mark["interval"]
    cut,done,drain = mark["cut"],mark["released"],mark["drain"]
    require(cut<start<end<drain<row["service"]["begin"] and done<drain and
            end-start>=case["delay"]*MS,"control writer timing")
    require(case["manual"] and "denied" in row["service"] and len(row["steps"])==2,
            "old training continued")
    concurrent = [call for call in row["calls"] if cut<=call[0]<drain]
    if row["arm"]=="inline":
        require(not concurrent,"inline still dispatching")
    return dict(written_ns=done-cut,blocked_ns=end-start,concurrent=len(concurrent),
                max_entry_ns=max(x-row["start"]-t for x,t in zip(row["admissions"],case["due"])))


def report(data,commit,trial,audit):
    from collections import Counter
    from capacity_plan import sha
    groups = {}
    losses = {way:[] for way in WAYS[1:]}
    for site in ("a","b"):
        raw = data[site]
        require(raw["proposals"]==sha(dict(arms=WAYS,delays=DELAYS)),"different write delays")
        results = audit(raw,site,commit,trial,WAYS)
        for delay in DELAYS:
            key = f"{site}/{delay}"
            arms = {arm:Counter() for arm in WAYS}
            for lag,rows in results:
                if lag==delay:
                    for arm,stats in rows.items():
                        arms[arm].update(stats)
            groups[key] = arms
            for arm in losses:
                for k in ("miss","urgent_miss"):
                    if arms[arm][k]>arms["inline"][k]:
                        losses[arm].append([key,k])
    return dict(groups=groups,losses=losses,release=False)
