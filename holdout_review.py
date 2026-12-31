"""E0. Recompute deadlines and training progress from raw clocks, then review both layers."""
from collections import Counter
from itertools import product
import json
from pathlib import Path
import sys

from clock_review import END, DEADLINE, p95
from holdout import design, schedule
from matrix_review import CELLS
from proposal import propose


def training_updates(r):
    tr=r["training"]
    ev=tr["final_eval"]
    updates=tr["updates"]
    if (not updates or tr["version"]!=len(updates)+1
            or tr["trainer_end"]==r["initial"] or tr["trainer_end"]!=ev["digest"]
            or ev["version"]!=tr["version"] or tr["trainer_cpu_ns"]<=0 or tr["reads"]
            or not 0<=ev["expected_reward"]<=1 or not 0<=ev["exact_matches"]<=32):
        raise ValueError("training or sample count")
    last=0
    for a,b in updates:
        if type(a)!=int or type(b)!=int or not last<=a<b or a>=END:
            raise ValueError("learner clock")
        last=b
    if updates[-1][1]<END-1_000_000:
        raise ValueError("missing concurrent learner")
    return updates


def measure(r, items, *, protected_clocks=None):
    records=r["records"]
    if len(records)!=len(items):
        raise ValueError("training or sample count")
    ev=r["training"]["final_eval"]
    updates=training_updates(r)
    if (not any(a<finish and begin<b
            for _,begin,finish,_ in records for a,b in updates)):
        raise ValueError("missing concurrent learner")
    waited=[]
    timely=set()
    due_by_id={}
    last=0
    expected=[[a,b] for a,b,c in product(range(4),range(4),range(8)) if (a+b+c)%4==0]
    for (due,start,finish,out),(scheduled,rid,chunk,retry) in zip(records,items):
        if (not all(type(t)==int for t in (due,start,finish)) or due!=scheduled
                or not max(due,last)<=start<finish or out!=expected[16*chunk:16*(chunk+1)]
                or any(type(v)!=int for pair in out for v in pair)):
            raise ValueError("arrival, clock or command")
        last=finish
        waited.append(start-due)
        origin=due_by_id.setdefault(rid,due)
        if protected_clocks is not None and rid%5==0:
            # Serial, non-overlapping attempts. The first completion is the earliest.
            protected_clocks.setdefault(rid,(origin,start,finish))
        # Count unique work. A retry does not reset the original deadline.
        if finish<=min(END,origin+DEADLINE):
            timely.add(rid)
    return dict(wait=p95(waited),timely=len(timely),
                protected=sorted(k for k in timely if k%5==0),
                steps=sum(b<=END for _,b in updates),matches=ev["exact_matches"])


def score(base,candidate,cost_ok):
    reasons=[]
    if set(base["protected"])-set(candidate["protected"]):
        reasons.append("protected")
    if candidate["timely"]<base["timely"]:
        reasons.append("service")
    if candidate["steps"]*10<base["steps"]*9 or candidate["matches"]!=32:
        reasons.append("training")
    if not cost_ok:
        reasons.append("cost")
    return dict(veto=reasons,win=not reasons and candidate["wait"]*10<=base["wait"]*9)


def verdict(pairs):
    result={}
    for method in ("P0","P1"):
        rows=[p[method] for p in pairs]
        veto=Counter(key for x in rows for key in x["veto"])
        wins=sum(x["win"] for x in rows)
        result[method]=dict(wins=wins,total=len(rows),veto=dict(veto),
            strategy="retest" if not veto and wins>=8 else "restore-S0")
    # Never upgrade a method on the strength of one workload draw.
    return dict(strategies=result,method="retain-P0",release=False)


def audit(data,sha,run):
    plan=propose()
    if (data["commit"]!=sha or data["run"]!=str(run) or data["plan"]!=plan
            or data["release"] is not False or len(data["runs"])!=9
            or type(data["seed"])!=int or not 0<=data["seed"]<2**52):
        raise ValueError("holdout identity or seal")
    pairs=[]
    checkpoints={}
    elapsed={}
    for j,g in enumerate(design(data["seed"])):
        case=g["case"]
        items=schedule(data["seed"],case)
        measured={}
        costs={}
        for arm,trial in zip(g["order"],data["runs"][3*j:3*j+3]):
            d=trial["receipt"]
            if (arm!=trial["arm"] or d["case"]!=case or d["seed"]!=data["seed"] or d["commit"]!=sha
                    or d["gc_mode"]!=plan["selected"].get(arm,"normal") or d["auto_promote"] is not False
                    or d["quota"]!=f'{g["quota"]} 10000' or d["admission"]!=plan["gate"]
                    or d["torch"]!="2.7.1+cpu" or d["ort"]!="1.22.1" or not d["cpus"]
                    or d["cpus"]!=data["runs"][0]["receipt"]["cpus"]
                    or type(trial["elapsed"])!=int or not 4*END<=trial["elapsed"]<=90_000_000_000
                    or [(r["model"],r["engine"]) for r in d["runs"]]!=[CELLS[i] for i in g["cells"]]):
                raise ValueError("budget or assignment")
            costs[arm]=trial["elapsed"]
            measured[arm]=[]
            end=0
            for r in d["runs"]:
                for key,value in [("trainer",r["initial"]),(r["model"],r["checkpoint"])]:
                    if not value or checkpoints.setdefault(key,value)!=value:
                        raise ValueError("unpaired model")
                if r["start"]<end:
                    raise ValueError("overlapping windows")
                clocks={}
                measured[arm].append(dict(measure(r,items,protected_clocks=clocks),clocks=clocks))
                end=r["start"]+max(END,r["records"][-1][2])
            if end-d["runs"][0]["start"]>trial["elapsed"]:
                raise ValueError("cost clock")
        elapsed[case]=costs
        for i,cell in enumerate(g["cells"]):
            row=dict(case=case,cell=cell)
            for method in ("P0","P1"):
                row[method]=score(measured["S0"][i],measured[method][i],
                                  costs[method]*10<=costs["S0"]*11)
                if "protected" in row[method]["veto"]:
                    base,new=measured["S0"][i],measured[method][i]
                    lost=sorted(set(base["protected"])-set(new["protected"]))
                    row[method]["losses"]=[(rid,base["clocks"][rid],new["clocks"][rid]) for rid in lost]
            pairs.append(row)
    if checkpoints["decoder"]==checkpoints["joint"]:
        raise ValueError("one model")
    return dict(pairs=pairs,elapsed=elapsed,checkpoints=checkpoints,**verdict(pairs))


if __name__=="__main__":
    result=audit(json.loads(Path("held.json").read_bytes()),sys.argv[1],sys.argv[2])
    print("HELD",result["strategies"],result["method"],result["release"])
