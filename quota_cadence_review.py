"""Recheck fences, phase clocks, identities, training and cgroup counters before any recommendation."""
from collections import Counter
from itertools import product
import json
from pathlib import Path
import sys

from alarm_review import require,same
from clock_review import END,DEADLINE
from dispatch_restore import simultaneous
from matrix_review import admission
from proposal_replay import order
from query_pair import RAY,validate_commands
from quota_cadence import PERIODS,STAT,plan
from rollback_cross_review import audit_window


def counters(w,items):
    ids = {rid for _,rid,_,retry in items if retry}
    points = [j for j,(_,idx) in enumerate(w["dispatch"]) if items[idx][1] in ids]
    i,j = points[0],points[-1]
    (first,t0,t1,a),(last,t2,t3,b) = w["stats"]
    ticks,records = w["dispatch"],w["records"]
    require(first==ticks[i][1] and last==ticks[j][1] and len(points)==120
            and ticks[i][0]<=t0<t1<=records[i][1]<records[j][2]<=t2<t3
            and (j+1==len(ticks) or t3<=ticks[j+1][0]),"wrong sampling boundary")
    require(set(a)==set(b)==set(STAT) and all(type(x)==int and x>=0 for x in (*a.values(),*b.values()))
            and all(b[k]>=a[k] for k in STAT),"invalid cgroup counters")
    return dict(**{k:b[k]-a[k] for k in STAT},read_ns=t1-t0+t3-t2,
                duration_ns=records[j][2]-records[i][0])


def inspect(data,label,rev,key,decision):
    seed = data["seed"]
    require(data["label"]==label and data["key"]==key and data["rev"]==rev and data["ray"]==RAY
            and type(seed)==int and 0<=seed<2**52 and len(data["trials"])==4,"wrong experiment")
    return inspect_runs(data,decision,[(p,str(p)) for p in PERIODS[label]],plan)


def inspect_runs(data,decision,assignments,arm_plan,observe=None,*,isolated=None,decoder="last"):
    rev,seed=data["rev"],data["seed"]
    require(len(data["trials"])==len(assignments),"wrong trial count")
    rows = [[a,b+4,c+8,16] for a,b,c in product(range(4),range(4),range(8)) if (a+b+c)%4==0]
    items = simultaneous(seed)
    checks,pairs = {},{}
    previous = 0
    for i,((period,mode),t) in enumerate(zip(assignments,data["trials"])):
        r = t["receipt"]
        require(r["trial"]==i and r["commit"]==rev and r["seed"]==seed and same(r["decision"],decision)
                and r["auto_promote"] is False and same(r["rows"],rows) and r["gc_mode"]=="buffer"
                and r["torch"]=="2.7.1+cpu" and r["ort"]=="1.22.1" and r["admission"]==admission()
                and 0<t["peak"]<=r["limit"]==4*2**30 and r["quota"]==f"{period} {period}"
                and (observe is not None or (len(r["cpus"])>=2 and r["cpus"]==data["trials"][0]["receipt"]["cpus"]))
                and previous<t["start"]<r["begin"]<r["end"]<t["stop"]
                and 4*END<t["stop"]-t["start"]<100_000_000_000 and len(r["runs"])==4,"runtime mismatch")
        validate_commands(r["commands"],decoder)
        previous = t["stop"]
        last = r["begin"]
        for arm,w in zip(arm_plan(seed,i),r["runs"]):
            require(w["model"]==decoder and w["engine"]=="ort" and w["arm"]==arm and w["start"]>last
                    and all(w[k] and checks.setdefault(k,w[k])==w[k] for k in ("checkpoint","initial")),
                    "mispaired window")
            if mode=="training-only" and isolated is not None:
                result,last = isolated(r,w)
                result.update(peak=t["peak"],elapsed=t["stop"]-t["start"])
                pairs.setdefault(arm,{}).setdefault(mode,[]).append(result)
                continue
            result,last = audit_window(w,arm,items,decision)
            result.update(counters(w,items),peak=t["peak"],elapsed=t["stop"]-t["start"])
            if observe is not None:
                result.update(observe(r,w,mode))
            pairs.setdefault(arm,{}).setdefault(mode,[]).append(result)
        require(last<r["end"],"window overrun")
    return pairs


def vote(a,b):
    veto = []
    if b["timely"]!=180 or b["p95_ns"]>DEADLINE:
        veto.append("deadline")
    if set(a["protected"])-set(b["protected"]) or any(y<x for x,y in zip(a["tenants"],b["tenants"])):
        veto.append("service")
    if b["steps"]*10<a["steps"]*9:
        veto.append("learning")
    if any(b[k]*10>a[k]*11 for k in ("elapsed","peak")):
        veto.append("cost")
    return veto


def compare(samples,rev,key):
    require(set(samples)=={"A","B"} and len({s["seed"] for s in samples.values()})==2
            and len({s["host"] for s in samples.values() if len(s["host"])==64})==2,"same draw")
    decision = order()
    pairs = {g:inspect(s,g,rev,key,decision) for g,s in samples.items()}
    votes = [vote(a,b) for d in pairs.values() for arm in d.values() for a,b in zip(arm["10000"],arm["1000"])]
    require(len(votes)==16,"incomplete comparison")
    wins = sum(not v for v in votes)
    return dict(pairs=pairs,wins=wins,veto=dict(Counter(k for v in votes for k in v)),
                decision="retest" if wins==16 else "keep-reference",release=False)


if __name__=="__main__":
    result = compare({g:json.loads(Path("cadence-"+g+".json").read_bytes()) for g in "AB"},*sys.argv[1:])
    print(json.dumps({k:v for k,v in result.items() if k!="pairs"}))
    Path("cadence-review.json").write_text(json.dumps(result,sort_keys=True))
