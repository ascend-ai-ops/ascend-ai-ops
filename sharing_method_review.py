"""Independently reconstruct paired windows and decide separately on methods and actions."""
from collections import Counter
from functools import partial
import json
from pathlib import Path
import sys

from alarm_review import require
from cpu_sharing_review import observe
from cut_review import fingerprint
from proposal_replay import order
from query_pair import RAY
from quota_cadence import plan
from quota_cadence_review import inspect_runs,vote
from sharing_draw import design,LABELS
from sharing_proposal import prior,verify,GOAL,METHODS,BUDGET


def schedule(seed,i):
    return plan(seed,0 if i<3 else 2)


def inspect(data,label,rev,key,proposal,decision):
    require(data["label"]==label and data["key"]==key and data["rev"]==rev and data["ray"]==RAY
            and data["proposal"]==fingerprint(proposal) and type(data["seed"])==int
            and 0<=data["seed"]<2**52 and len(data["trials"])==6,"label, assignment or budget")
    first = data["trials"][0]["receipt"]
    for t in data["trials"]:
        r = t["receipt"]
        require(r["original"]["mask"]==first["original"]["mask"]
                and len({w["training"]["train_mask"]["pid"] for w in r["runs"]})==1,"placement")
    layout = [(10000,m) for m in design(label,proposal)]
    return inspect_runs(data,decision,layout,schedule,partial(observe,increment=GOAL["step_change"]))


def score(a,b):
    reasons = vote(a,b)
    if b["steps"]<GOAL["minimum_steps"]:
        reasons.append("floor")
    improvement = b["timely"]>a["timely"] or 10*b["duration_ns"]<=9*a["duration_ns"]
    return dict(clear=not reasons,win=not reasons and improvement,veto=reasons)


def judge(results):
    old,new = (results[m] for m in METHODS)
    gains = [new["draws"][g]["wins"]-old["draws"][g]["wins"] for g in LABELS]
    stable = min(gains)>0 and new["action"]=="retest" and new["charge_ns"]*10<=11*old["charge_ns"]
    return dict(gains=gains,method="retest-P1" if stable else "keep-P0",release=False)


def compare(samples,proposal,rev,key):
    development = prior()
    verify(proposal,rev,key,development)
    require(set(samples)==set(LABELS),"incomplete job set")
    all_samples = list(samples.values())+[s for d in development for s in d["samples"].values()]
    for field in ("host","seed"):
        require(len({d[field] for d in all_samples})==7,"reused host or stream")
    decision = order()
    pairs = {g:inspect(s,g,rev,key,proposal,decision) for g,s in samples.items()}
    results = {}
    for m in METHODS:
        selected = proposal["methods"][m]["selection"]
        draws = {}
        for g,groups in pairs.items():
            votes = [score(a,b) for d in groups.values() for a,b in zip(d["free"],d[selected])]
            require(len(votes)==8,"incomplete pairing")
            draws[g] = dict(clear=sum(v["clear"] for v in votes),wins=sum(v["win"] for v in votes),
                            veto=dict(Counter(k for v in votes for k in v["veto"])))
        wins = sum(d["wins"] for d in draws.values())
        clear = sum(d["clear"] for d in draws.values())
        charge = proposal["cpu_ns"][m]+sum(t["stop"]-t["start"] for s in samples.values()
                                           for t in s["trials"] if t["receipt"]["mode"]==selected)
        results[m] = dict(selected=selected,draws=draws,wins=wins,clear=clear,charge_ns=charge,
                          charge_per_win=charge//wins if wins else None,
                          action="retest" if clear==BUDGET["test_windows"] else "restore-free")
    return dict(pairs=pairs,results=results,**judge(results))


if __name__=="__main__":
    result = compare({g:json.loads(Path("held-"+g+".json").read_bytes()) for g in LABELS},
                     json.loads(Path("proposal.json").read_bytes()),*sys.argv[1:])
    print(json.dumps({k:v for k,v in result.items() if k!="pairs"},sort_keys=True))
    Path("method-review.json").write_text(json.dumps(result,sort_keys=True))
