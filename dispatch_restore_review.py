"""Audit both rollback orders from arrival clocks and attempts without using the queue implementation."""
from itertools import product
import json
from pathlib import Path
import sys

from alarm_review import require,same
from proposal_replay import order
from dispatch_restore import simultaneous
from holdout_review import measure
from matrix_review import admission,CELLS
from retry_delivery import deliveries


def replay(items,trace,records,switches,first,decision):
    require(len(items)==len(trace)==len(records)==240,"incomplete dispatch")
    original = {rid:t for t,rid,_,retry in items if not retry}
    pending = set(range(len(items)))
    sent = set()
    tickets = {k:[k,1,decision["goal"],v] for k,v in (("method","P1"),("policy","protected"))}
    kinds = [first,"method" if first=="policy" else "policy"]
    expected,ordered = [],[]
    last = 0
    for n,((tick,index),record) in enumerate(zip(trace,records)):
        require(type(tick)==type(index)==int and last<=tick<=record[1],"dispatch clock")
        waiting = [i for i in pending if items[i][0]<=tick]
        eligible = [i for i in waiting if not items[i][3] or items[i][1] in sent]
        def priority(i):
            rid = items[i][1]
            return rid%5!=0,original[rid],i
        require(eligible,"no ready work")
        planned = min(eligible,key=priority) if tickets["policy"][-1]=="protected" else min(eligible)
        selected = planned
        if kinds and len(waiting)>=20 and (not expected or n>=expected[0]["index"]+5):
            k = kinds.pop(0)
            before = tickets.copy()
            tickets[k] = [k,2,decision["goal"],"fifo" if k=="policy" else "P0"]
            if k=="policy":
                selected = min(eligible)
            offer = decision["choices"][tickets["method"][-1]]
            expected.append(dict(kind=k,index=n,tick=tick,backlog=len(waiting),before=before,
                                 after=tickets.copy(),valid={role:role!=k for role in tickets},
                                 previous_offer="withdrawn" if k=="method" else offer,offer=offer,
                                 planned=planned,selected=selected,replay="refused"))
        require(index==selected and record[0]==items[index][0],"stale or misranked work")
        ordered.append(items[index])
        pending.remove(index)
        sent.add(items[index][1])
        last = record[2]
    require(not kinds and not pending and same(expected,switches),"invalid withdrawal receipt")
    return ordered


def audit(r,sha,key):
    decision = order()
    seed = r["seed"]
    rows = [[a,b+4,c+8,16] for a,b,c in product(range(4),range(4),range(8)) if (a+b+c)%4==0]
    require(r["key"]==key and r["commit"]==sha and same(r["decision"],decision)
            and r["auto_promote"] is False and type(seed)==int and 0<=seed<2**52
            and same(r["rows"],rows) and r["quota"]=="10000 10000" and r["cpus"]
            and r["limit"]==4*2**30 and r["gc_mode"]=="buffer" and r["admission"]==admission()
            and r["torch"]=="2.7.1+cpu" and r["ort"]=="1.22.1"
            and len(r["withdrawals"])==len(r["runs"])==4,"wrong deployment or approval")
    items = simultaneous(seed)
    checkpoints,results = {},{}
    last = r["begin"]
    for cell,w,log in zip(CELLS,r["runs"],r["withdrawals"]):
        model,engine = cell
        require((w["model"],w["engine"])==cell and w["start"]>last,"window overlap or substitution")
        for name,value in (("learner",w["initial"]),(model,w["checkpoint"])):
            require(value and checkpoints.setdefault(name,value)==value,"unpaired weights")
        first = "policy" if engine=="torch" else "method"
        ordered = replay(items,w["dispatch"],w["records"],log,first,decision)
        metric = measure(w,ordered)
        d = deliveries(ordered,w["records"])
        require(d["unique"]==180 and d["lost"]==60 and metric["matches"]==32,"training or retry gap")
        last = w["start"]+max(w["records"][-1][2],w["training"]["updates"][-1][1])
        results[model+"/"+engine] = dict(first=first,replaced=sum(x["planned"]!=x["selected"] for x in log),
            steps=metric["steps"],timely=d["timely"],protected=len(d["protected"]),p95_ns=d["p95_ns"])
    require(last<r["end"] and checkpoints["joint"]!=checkpoints["decoder"] and
            any(v["replaced"] for v in results.values()),"ineffective drill")
    return dict(cells=results,attempts=960,unique=720,withdrawals=8,release=False)


if __name__=="__main__":
    file,sha,key = sys.argv[1:]
    print(json.dumps(audit(json.loads(Path(file).read_bytes()),sha,key),sort_keys=True))
