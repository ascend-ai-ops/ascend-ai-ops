"""Stop at the first proof commit while other service writes have accumulated."""
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import get_context
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic_ns
from unittest.mock import patch

import proof_pipeline as flow
from handoff_interruption import sample
from handoff_pair import pair,reconcile
from slot_protocol import sha
from slot_review import need

CUTS = ("before_commit","after_commit")


def child(path,mode,cut,inputs,order,attempt):
    keys = [k for k,_ in inputs]
    waiting,proceed = Event(),Event()
    original = flow.confirm

    def intercept(db,*args):
        waiting.set()
        need(proceed.wait(10),"confirmation barrier")

        def boundary(sql):
            if cut=="before_commit" and sql.strip().upper()=="COMMIT":
                os._exit(91)
        db.set_trace_callback(boundary)
        original(db,*args)
        if cut=="after_commit":
            os._exit(92)
        raise ValueError("commit not observed")

    with pair(path,order,attempt,keys,create=True) as stores,patch.object(flow,"confirm",intercept):
        with ThreadPoolExecutor(1) as writer,ThreadPoolExecutor(1) as proof:
            pipeline = flow.Pipeline(mode,writer,proof,*stores)
            events = []
            for key,body in inputs:
                i = int(key.split("/")[-1])
                event = dict(index=i)
                pipeline.submit(event,(key,i,body,None),"quiet",0,0)
                events.append(event)
            need(waiting.wait(8),"no stage")
            count = {"serial":1,"decoupled":len(keys),"capped":4,"pruned":4}[mode]
            if mode!="serial":
                pipeline.tasks[count-1].result(timeout=8)
            observed = [[k,e["consumed"],e["finished"]] for (k,_),e in zip(inputs,events)
                        if e.get("state")=="accept"]
            need(len(observed)==count and not any("accounted" in e for e in events),"incomplete queue")
            Path(path,"ready.json").write_text(json.dumps([observed,monotonic_ns()]))
            proceed.set()
            pipeline.drain()
    raise ValueError("missed interruption")


def partition(state):
    # A missing witness does not authorize repetition of a possibly observed service.
    hold = set(state["unconfirmed"])
    return dict(confirmed=[r[0] for r in state["accepted"]],hold=sorted(hold),
                not_started=sorted(set(state["pending"])-hold),release=False)


def run(inputs,order):
    keys = [k for k,_ in inputs]
    records = []
    for mode in flow.ARMS:
        for cut in CUTS:
            attempt = sha([order,mode,cut])
            with TemporaryDirectory() as path:
                proc = get_context("spawn").Process(target=child,args=(path,mode,cut,inputs,order,attempt))
                proc.start()
                proc.join(20)
                if proc.is_alive():
                    proc.terminate()
                    proc.join()
                    raise TimeoutError("stalled confirmation")
                need(proc.exitcode==91+CUTS.index(cut),"missed proof cut")
                observed,barrier = json.loads(Path(path,"ready.json").read_bytes())
                with pair(path,order,attempt,keys) as stores:
                    try:
                        reconcile(stores,order,attempt,keys)
                    except ValueError as error:
                        need(str(error)=="open partition","wrong refusal")
                    else:
                        raise ValueError("published open ledger")
                    for db in stores:
                        db.seal()
                    closed = reconcile(stores,order,attempt,keys)
                with pair(path,order,attempt,keys) as stores:
                    reopened = reconcile(stores,order,attempt,keys)
                records.append(dict(mode=mode,cut=cut,exit=proc.exitcode,attempt=attempt,
                                    observed=observed,barrier=barrier,closed=closed,
                                    reopened=reopened,disposition=partition(reopened)))
    return records


def verify(records,inputs,order):
    keys = [k for k,_ in inputs]
    expected = [(m,c) for m in flow.ARMS for c in CUTS]
    need([(r["mode"],r["cut"]) for r in records]==expected,"missing crash")
    summary = {}
    for r in records:
        name,cut = r["mode"],r["cut"]
        attempt = sha([order,name,cut])
        need(r["attempt"]==attempt and r["exit"]==91+CUTS.index(cut),"wrong boundary")
        n = {"serial":1,"decoupled":6,"capped":4,"pruned":4}[name]
        stages = r["observed"]
        need([entry[0] for entry in stages]==keys[:n],"wrong in-flight keys")
        last = 0
        for _,stamp,done in stages:
            need(last<stamp<=done<=r["barrier"],"reversed stage")
            last = done
        passed = int(cut=="after_commit")
        hold = keys[passed:n]
        identity = sha([order,attempt,sorted(keys)])
        accepted = [[keys[0],stages[0][1],inputs[0][1]]] if passed else []
        need(r["closed"]==r["reopened"]==dict(accepted=accepted,unconfirmed=hold,
             pending=keys[passed:],partitions=[sha([identity,i]) for i in range(2)],release=False),
             "incorrect recovery")
        need(r["disposition"]==dict(confirmed=keys[:passed],hold=hold,not_started=keys[n:],release=False),
             "uncertain action marked as safe")
        summary.setdefault(name,{})[cut] = dict(confirmed=passed,hold=len(hold),not_started=len(keys)-n)
    return summary


if __name__=="__main__":
    inputs,order = sample()
    records = run(inputs,order)
    summary = verify(records,inputs,order)
    Path("proof-crash.json").write_text(json.dumps(dict(commit=sys.argv[1],run=sys.argv[2],
         records=records,summary=summary,release=False),sort_keys=True,indent=2)+"\n")
    print(json.dumps(summary,sort_keys=True))
