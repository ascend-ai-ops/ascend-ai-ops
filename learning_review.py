"""Audit fixed-budget learner-only windows and concurrent controls, without granting capacity."""
from collections import Counter
import json
from pathlib import Path
from statistics import median
import sys

from alarm_review import require
from clock_review import END,DEADLINE
from cpu_sharing_review import movement,observe
from holdout_review import training_updates
from learning_draw import LABELS,layout
from proposal_replay import order
from query_pair import RAY
from quota_cadence import plan
from quota_cadence_review import inspect_runs
from sharing_proposal import GOAL


def isolated(r,w):
    require(r["mode"]=="training-only" and "dispatch" not in w
            and all(w[k]==[] for k in ("records","threads","work_ns","stats","switches")),
            "unexpected inference work")
    updates = training_updates(w)
    require(w["training"]["final_eval"]["exact_matches"]==32,"training quality")
    return dict(steps=sum(b<=END for a,b in updates)),w["start"]+updates[-1][1]


def classify(alone,mixed):
    floor = GOAL["minimum_steps"]
    if alone<floor and mixed<floor:
        return "both-below"
    if alone<floor:
        return "only-alone-below"
    return "only-mixed-below" if mixed<floor else "both-clear"


def report(group):
    pairs = []
    for arm,values in group.items():
        alone,mixed = values["training-only"],values["free"]
        require(len(alone)==len(mixed)==2,"missing pair")
        for i,(a,b) in enumerate(zip(alone,mixed)):
            x,y = a["steps"],b["steps"]
            pairs.append(dict(arm=arm,repeat=i+1,alone=x,mixed=y,loss=x-y,
                              category=classify(x,y),timely=b["timely"],protected=len(b["protected"]),
                              deadlines=b["timely"]==180 and b["p95_ns"]<=DEADLINE))
    require(len(pairs)==8,"missing calibration")
    counts = dict(Counter(p["category"] for p in pairs))
    return dict(pairs=pairs,counts=counts,median_loss=median(p["loss"] for p in pairs),
                complete=sum(p["deadlines"] and p["mixed"]>=GOAL["minimum_steps"] for p in pairs))


def measurements(data,modes,decision,*,decoder="last"):
    cpus = data["trials"][0]["receipt"]["cpus"]
    require(len(cpus)>=2 and cpus==sorted(set(cpus)),"CPU set")
    for t,mode in zip(data["trials"],modes):
        r = t["receipt"]
        main = r["original"]
        require(r["mode"]==mode and r["cpus"]==cpus,"unexpected mode or placement")
        movement(main,main,main["pid"],cpus,0)
        first = r["runs"][0]["training"]["train_mask"]
        require(first["pid"]!=main["pid"],"shared process")
        for w in r["runs"]:
            movement(first,w["training"]["train_mask"],first["pid"],cpus,0)
    groups = inspect_runs(data,decision,[(10000,m) for m in modes],plan,observe,isolated=isolated,decoder=decoder)
    return groups


def review(samples,rev,key):
    require(set(samples)==set(LABELS),"incomplete jobs")
    for field in ("host","seed"):
        require(len({s[field] for s in samples.values()})==4,"reused host or seed")
    result = {}
    decision = order()
    for label,data in samples.items():
        require(data["rev"]==rev and data["key"]==key and data["label"]==label and data["ray"]==RAY
                and len(data["host"])==64 and type(data["seed"])==int and 0<=data["seed"]<2**52
                and len(data["trials"])==4,"assignment")
        groups = measurements(data,layout(label),decision)
        result[label] = report(groups)
    return dict(hosts=result,minimum=GOAL["minimum_steps"],release=False)


if __name__=="__main__":
    result = review({g:json.loads(Path("learning-"+g+".json").read_bytes()) for g in LABELS},*sys.argv[1:])
    print(json.dumps(result,sort_keys=True))
    Path("learning-review.json").write_text(json.dumps(result,sort_keys=True))
