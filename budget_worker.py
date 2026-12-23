"""Fault worker for the real journey. Locks never span observation, file I/O or training."""
import json
import os
import signal
import sys
from time import monotonic_ns

from durable_budget import transaction
from journey_budget import Stop
from journey_run import BOOK, attempt, restore
from volume_trial import docker


def kill_if(selected,point):
    if selected==point:
        os.kill(os.getpid(),signal.SIGKILL)


def work(op,cut,run,item,**args):
    pid = os.getpid()
    if op=="reserve":
        with transaction(BOOK,run) as db:
            db.reserve(**item,now=monotonic_ns())
            kill_if(cut,"during")
    elif op=="dispatch":
        with transaction(BOOK,run) as db:
            db.claim(item,pid)
            line = db.c.lines[db.c.index]
        def record(event):
            with transaction(BOOK,run) as db:
                db.observe(item,pid,event)
        attempt(args["scope"],2*item["n"]-1,line,args["stimulus"],item["allowed"],item,record)
    elif op=="settle":
        with transaction(BOOK,run) as db:
            if not db.pending or db.pending[0]!=item or not db.pending[2]:
                raise Stop("no unsettled observation")
            pre = db.pending[2]
        side = pre["first"]["decision"]["route"]
        ledger = (json.loads(docker("exec","copy-"+side,"python","-B","site_guard.py","audit"))
                  if side else dict(grants=[],trace=[]))
        receipt = None
        if pre["armed"] and not args.get("withhold"):
            receipt = json.loads(docker("exec","client","python","-B","journey_node.py","receipt",
                                        str(item["n"])))
        with transaction(BOOK,run) as db:
            db.settle(item,receipt,ledger)
            kill_if(cut,"during")
    elif op=="restore":
        with transaction(BOOK,run) as db:
            db.claim_restore(pid,item["challenge"])
            kill_if(cut,"during")
        results = restore("clean",item["challenge"])
        with transaction(BOOK,run) as db:
            db.record_restore(pid,results)
    else:
        raise ValueError("unknown operation")
    kill_if(cut,"after")


if __name__=="__main__":
    print("ready",flush=True)
    try:
        work(**json.loads(sys.stdin.readline()))
    except Stop as error:
        print(str(error))
        sys.exit(42)
