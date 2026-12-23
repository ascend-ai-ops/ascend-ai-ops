"""Disposable controller process, with its own persistent database and no receiver volume."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
import os
import sys

from recipient_book import Book
from ticket_client import call

HOST = "127.0.0.1"
DB = "/state/control.db"


def run(action,p):
    epoch,orders,store = p["epoch"],p["orders"],p["store"]
    run_id = p["run"]
    with closing(Book(DB,run_id,action=="dispatch" and epoch==1)) as ledger:
        if action=="dispatch":
            ledger.begin(store,orders,p["origin"])

            def try_once(order):
                with closing(Book(DB,run_id)) as client:
                    return client.claim(epoch,order[2])

            result = []
            for order in orders:
                with ThreadPoolExecutor(2) as pool:
                    grants = [g for g in pool.map(try_once,[order,order]) if g]
                if grants!=[[store,order]]:
                    raise RuntimeError("incorrect send count")
                result.append(call(HOST,*grants[0]))
            if result!=[{"status":"no_reply"}]*len(orders):
                raise RuntimeError("missing interruption")
            if epoch==1:
                # The caller received no durable reply, including for successful writes.
                os._exit(73)
            return result
        if action=="probe":
            return [call(HOST,store,o,False) for o in orders]
        if action=="recover":
            if p.get("fence"):
                if not ledger.seal(epoch,p["fence"],p["observed"]):
                    return dict(blocked=True,state=ledger.snapshot(),probes=[
                        call(HOST,store,o,False) for o in orders])
            probes = [call(HOST,store,o,False) for o in orders]
            results = [ledger.observe(epoch,o[2],r) for o,r in zip(orders,probes)]
            reclaims = [ledger.claim(epoch,o[2]) for o in orders]
            return dict(probes=probes,results=results,reclaims=reclaims,state=ledger.snapshot())
        if action=="review":
            seal = p["fence"]["seal"]
            def vote(i,decision,mark=seal,reviewer="owner"):
                return ledger.decide(orders[i][2],1,mark,"case-"+str(i),decision,"ops",reviewer)
            votes = [vote(0,"retry"),vote(2,"retry","stale"),vote(2,"retry",reviewer="ops"),
                     vote(2,"retry"),vote(2,"retry"),vote(4,"cancel")]
            return dict(votes=votes,state=ledger.snapshot())
        if action=="conflict":
            prior = p["original"]
            key = prior["order"][2]
            altered = dict(prior,ticket=prior["ticket"]+100)
            return dict(probe=altered,attempts=[ledger.observe(epoch,key,altered),
                        ledger.observe(epoch,key,prior),ledger.claim(epoch,key)],state=ledger.snapshot())
        if action=="late":
            original = p["late"]
            return dict(outcome=ledger.observe(1,original["order"][2],original),state=ledger.snapshot())
        if action=="stale":
            return [call(HOST,store,o) for o in orders]
        raise ValueError(action)


if __name__=="__main__":
    print(json.dumps(run(sys.argv[1],json.load(sys.stdin))))
