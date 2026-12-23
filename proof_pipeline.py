"""Compare the service and confirmation queues without changing durable ownership."""
from collections import Counter,deque
from itertools import product
from pathlib import Path
from random import Random
import sqlite3
from threading import get_native_id
from time import monotonic_ns as clock,sleep

from delivery_pressure import confirmed_contract,file_probe,SIZE
from handoff_store import Ledger
from irregular import RAY
from slot_protocol import MS,sha
from slot_review import need

ARMS = ("serial","decoupled","capped","pruned")
EXTENDED = ARMS+("fenced","reserve")
CAP = 4
RESERVE = 66*MS
LOAD = {"clear":(0,0),"proof":(65,0),"both":(65,73)}


def contract(commit,run):
    spec = confirmed_contract(commit,run)
    for k in ("arrivals","probes","threshold","priority_db"):
        del spec[k]
    return dict(spec,pipeline=True,ray=RAY,modes=list(ARMS),cap=CAP,pressure=LOAD,
                assignment="by slot modulo 16",priority="per request",copies=2,
                confirmation="same WAL, separate FULL connection",release=False)


def schedule(seed):
    rng = Random(seed)
    strata = list(product(LOAD,("retain","revoke"),("single","double","absent")))
    rng.shuffle(strata)
    for j,(load,old,shape) in enumerate(strata):
        pos = rng.randint(13,15)
        arrivals = [0]+[i*10+rng.randint(-3,3) for i in range(1,64)]
        priority = [0,32,48]
        if shape!="absent":
            priority.append(pos+2)
        if shape=="double":
            priority.append(pos+1)
            arrivals[pos+2] = arrivals[pos+1]
        lag,delay = LOAD[load]
        approval = "prompt" if old=="retain" else ("issue_late" if shape=="single" else "deliver_late")
        common = dict(stratum=f"{load}/{old}/{shape}",site="flush",at=pos,ms=delay,
                      second_ms=delay,proof_at=pos-2,proof_ms=lag,old=old,approval=approval,
                      priority=sorted(priority),train=rng.randint(80,130)*MS,
                      arrivals=[v*MS for v in arrivals])
        order = ARMS[j%4:]+ARMS[:j%4]
        for reverse in (False,True):
            for name in order[::-1] if reverse else order:
                yield dict(common,mode=name,reverse=reverse)


def open_proof(store):
    path = store.db.execute("PRAGMA database_list").fetchone()[2]
    db = sqlite3.connect(Path(path).as_uri()+"?mode=rw",uri=True,check_same_thread=False)
    try:
        db.execute("PRAGMA synchronous=FULL")
        need(db.execute("PRAGMA journal_mode").fetchone()==("wal",)
             and db.execute("PRAGMA synchronous").fetchone()==(2,),"weak confirmation")
        return db
    except Exception:
        db.close()
        raise


def confirm(db,scope,key,body,until,event,lag):
    event.update(proof_started=clock(),witness_id=get_native_id())
    if lag:
        sleep(lag/1000)
    event["proof_ready"] = clock()
    done,stamp = event["finished"],event["consumed"]
    need(event["state"]=="accept" and stamp<=done and (until is None or done<until),"invalid stage")
    digest = sha([scope,key,stamp,body,done,until])
    with db:
        db.execute("BEGIN IMMEDIATE")
        need(db.execute("SELECT closed FROM binding WHERE id=1").fetchone()==(0,),"sealed")
        need(db.execute("SELECT stamp,body FROM finished WHERE k=?",(key,)).fetchone()==(stamp,body),
             "missing staged receipt")
        db.execute("INSERT INTO proof VALUES(?,?,?,?)",(key,done,until,digest))
    event["accounted"] = clock()


class Pipeline:
    """One service thread. Only the separate confirmation worker uses the second connections."""
    def __init__(self,mode,writer,witness,primary,secondary):
        need(mode in EXTENDED,"unregistered method")
        self.mode,self.writer,self.witness = mode,writer,witness
        self.stores = (primary,secondary)
        self.connections = []
        self.tasks = []
        self.outstanding = deque()
        try:
            for db in self.stores:
                self.connections.append(open_proof(db))
        except Exception:
            for db in self.connections:
                db.close()
            raise

    def submit(self,event,args,site,delay,lag):
        event["enqueued"] = clock()
        self.tasks.append(self.writer.submit(self.write,event,args,site,delay,lag))

    def write(self,event,args,site,delay,lag):
        key,index,body,limit = args
        start = clock()
        event.update(started=start,writer_id=get_native_id())
        bounded = self.mode in ("capped","pruned","fenced","reserve")
        fence = limit is not None and (self.mode=="fenced" or
                 self.mode=="reserve" and limit-start<=RESERVE)
        if fence:
            while self.outstanding:
                self.outstanding.popleft().result(timeout=8)
        elif bounded and len(self.outstanding)>=CAP:
            self.outstanding.popleft().result(timeout=8)
        now = clock()
        event["admitted"] = now
        if self.mode in ("pruned","fenced","reserve") and limit is not None and now>=limit:
            event.update(pruned=True,state="discard",writing=now,consumed=now,finished=now,released=clock())
            return
        if site=="flush":
            event["flush"] = file_probe(body,delay)
        part = int(index%16==0)
        store = self.stores[part]
        # Stage under exactly the old transaction and post-commit deadline check.
        event.update(Ledger.deliver(store,*args))
        if event["state"]=="accept":
            receipt = self.connections[part],store.scope,key,body,limit,event,lag
            if self.mode=="serial":
                confirm(*receipt)
            else:
                self.outstanding.append(self.witness.submit(confirm,*receipt))
        event["released"] = clock()

    def drain(self):
        # Join both queues even when one future failed. Never seal on a failed write.
        errors = []
        try:
            for queue in (self.tasks,self.outstanding):
                for task in queue:
                    try:
                        task.result()
                    except Exception as error:
                        errors.append(error)
            if errors:
                raise errors[0]
        finally:
            for db in self.connections:
                db.close()


if __name__=="__main__":
    import json
    import sys
    Path("slot-seal.json").write_text(json.dumps(contract(*sys.argv[1:]),sort_keys=True)+"\n")
