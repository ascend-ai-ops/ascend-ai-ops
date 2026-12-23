"""Crash a local source writer at four publication boundaries using retained model replies."""
from multiprocessing import get_context
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic_ns,sleep

from handoff_pair import pair,reconcile
from handoff_store import Ledger
from slot_protocol import sha
from slot_review import need


def crash(stage):
    os._exit(80+stage)


def stop_after_insert(db,path):
    original = db.accept

    def interrupt(scope,key,i,body,until):
        status,stamp = original(scope,key,i,body,until)
        need(status=="accept" and stamp<until,"missed staging point")
        while monotonic_ns()<until:
            sleep(.001)
        Path(path,"interrupt.json").write_text(json.dumps([key,stamp,until,monotonic_ns()]))
        crash(1)
    db.accept = interrupt


def run_child(path,order,attempt,inputs,point):
    keys = [k for k,_ in inputs]
    if point==0:
        db = Ledger(Path(path,"old.db"),order,keys,"writer")
        stop_after_insert(db,path)
        k,body = inputs[-1]
        db.deliver(k,int(k.split("/")[1]),body,monotonic_ns()+150_000_000)
        raise ValueError("did not stop")
    with pair(path,order,attempt,keys,create=True) as stores:
        for n,(k,body) in enumerate(inputs):
            i = int(k.split("/")[1])
            db = stores[i%16==0]
            deadline = None
            if point==1 and n==len(inputs)-1:
                stop_after_insert(db,path)
                deadline = monotonic_ns()+150_000_000
            need(db.deliver(k,i,body,deadline)["state"]=="accept","delivery")
        if point==2:
            crash(2)
        stores[0].seal()
        if point==3:
            crash(3)
        stores[1].seal()
        crash(4)


def run(inputs,order):
    keys = [k for k,_ in inputs]
    trace = []
    for point in range(5):
        attempt = sha([order,point])
        with TemporaryDirectory() as path:
            p = get_context("spawn").Process(target=run_child,args=(path,order,attempt,inputs,point))
            p.start()
            p.join(10)
            if p.is_alive():
                p.terminate()
                p.join()
                raise TimeoutError("writer")
            need(p.exitcode==80+max(1,point),"wrong crash boundary")
            frame = dict(point=point,exit=p.exitcode,attempt=attempt)
            if point<2:
                frame["cut"] = json.loads(Path(path,"interrupt.json").read_bytes())
            if point==0:
                old = Ledger(Path(path,"old.db"),order,keys,"writer")
                frame["naive_seal"] = old.seal()
                old.close()
            else:
                with pair(path,order,attempt,keys) as stores:
                    frame["closed"] = [s.db.execute("SELECT closed FROM binding").fetchone()[0] for s in stores]
                    try:
                        reconcile(stores,order,attempt,keys)
                        frame["visible"] = True
                    except ValueError as error:
                        need(str(error)=="open partition","wrong denial")
                        frame["visible"] = False
                    for s in stores:
                        s.seal()
                    frame["result"] = reconcile(stores,order,attempt,keys)
                with pair(path,order,attempt,keys) as stores:
                    frame["reopen"] = reconcile(stores,order,attempt,keys)
            trace.append(frame)
    return trace


def audit(trace,inputs,order):
    keys = [k for k,_ in inputs]
    need(len(trace)==5,"incomplete crash series")
    for point,t in enumerate(trace):
        attempt = sha([order,point])
        need(t["point"]==point and t["exit"]==80+max(1,point) and t["attempt"]==attempt,"boundary")
        if point<2:
            key,stamp,until,stop = t["cut"]
            need(key==keys[-1] and 0<stamp<until<=stop,"interruption clock")
        if point==0:
            need(t["naive_seal"]==[[key,stamp,inputs[-1][1]]],"no counterexample")
            continue
        need(t["closed"]==[int(point>=3),int(point==4)] and t["visible"] is (point==4),"partial exposure")
        r = t["result"]
        pending = [keys[-1]] if point==1 else []
        identity = sha([order,attempt,sorted(keys)])
        need(r==t["reopen"] and r["release"] is False and
             r["partitions"]==[sha([identity,i]) for i in range(2)] and
             r["pending"]==r["unconfirmed"]==pending and
             all(type(stamp)==int and stamp>0 for _,stamp,_ in r["accepted"]) and
             sorted([k,b] for k,_,b in r["accepted"])==sorted([k,b] for k,b in inputs if k not in pending),
             "recovery result")
    return dict(naive_unconfirmed=1,guarded_unconfirmed_billed=0,blocked_partial=3,verified_reopens=4,release=False)


def sample():
    from handoff_archive import lanes
    seal,source,_,_,_ = lanes()
    by_key = {k:body for k,_,body in source["accepted"]}
    keys = ["1/"+str(i) for i in (0,1,2,3,4,5)]
    return [[k,by_key[k]] for k in keys],sha([seal,keys])


if __name__=="__main__":
    inputs,order = sample()
    trace = run(inputs,order)
    print(json.dumps(audit(trace,inputs,order)))
    Path("interruption.json").write_text(json.dumps(trace,indent=2,sort_keys=True)+"\n")
