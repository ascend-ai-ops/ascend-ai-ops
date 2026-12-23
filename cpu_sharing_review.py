"""Check measured scheduling state and reject service or training tradeoffs."""
from collections import Counter
import json
from pathlib import Path
import sys

from alarm_review import require,same
from cpu_sharing import LOWER,MODES,design,schedule
from proposal_replay import order
from query_pair import RAY
from quota_cadence_review import inspect_runs,vote


def movement(first,last,pid,mask,nice):
    for snapshot in (first,last):
        require(type(pid)==int and pid>0 and snapshot["pid"]==pid and same(snapshot["mask"],mask)
                and type(snapshot["nice"])==int and snapshot["nice"]==nice
                and len(snapshot["sched"])==3 and all(type(x)==int and x>=0 for x in snapshot["sched"]),
                "different main thread or priority")
    delta = [b-a for a,b in zip(first["sched"],last["sched"])]
    require(min(delta)>=0,"counter rollback")
    return dict(run_ns=delta[0],wait_ns=delta[1],switches=delta[2])


def observe(r,w,mode,*,increment=LOWER):
    original = r["original"]
    mask = original["mask"][:1] if mode in ("pin","both") else original["mask"]
    base = original["nice"]
    require(r["mode"]==mode and r["cpus"]==mask and len(original["mask"])>=2
            and original["mask"]==sorted(set(original["mask"])) and base==0,"placement not applied")
    before,after = w["threads"]
    train = w["training"]["train_mask"]
    require(train["pid"]!=original["pid"],"missing learner")
    lower = base+(increment if mode in ("nice","both") else 0)
    if mask==original["mask"]:
        movement(original,before["infer"],original["pid"],mask,base)
    movement(train,before["learn"],train["pid"],mask,lower)
    inf = movement(before["infer"],after["infer"],original["pid"],mask,base)
    learn = movement(before["learn"],after["learn"],train["pid"],mask,lower)
    require(inf["run_ns"]>0,"no inference runtime")
    return dict(infer=inf,learn=learn)


def inspect(data,label,rev,key,decision):
    require(data["label"]==label and data["key"]==key and data["rev"]==rev and data["ray"]==RAY
            and type(data["seed"])==int and 0<=data["seed"]<2**52 and len(data["trials"])==8,"experiment")
    first = data["trials"][0]["receipt"]
    for t in data["trials"]:
        r = t["receipt"]
        require(same(r["original"]["mask"],first["original"]["mask"]) and
                len({w["training"]["train_mask"]["pid"] for w in r["runs"]})==1,"different actors")
    return inspect_runs(data,decision,[(10000,m) for m in design(label)],schedule,observe)


def summarize(pairs):
    report = {}
    for mode in MODES[1:]:
        draws = {}
        for g,d in pairs.items():
            votes = [vote(a,b) for arm in d.values() for a,b in zip(arm["free"],arm[mode])]
            require(len(votes)==8,"missing trials")
            draws[g] = dict(clear=sum(not v for v in votes),veto=dict(Counter(k for v in votes for k in v)))
        report[mode] = dict(draws=draws,decision="retest" if all(x["clear"]==8 for x in draws.values())
                            else "keep-reference")
    return report


def compare(samples,rev,key):
    require(set(samples)=={"A","B"} and len({s["seed"] for s in samples.values()})==2
            and len({s["host"] for s in samples.values() if len(s["host"])==64})==2,"not independent")
    decision = order()
    pairs = {g:inspect(s,g,rev,key,decision) for g,s in samples.items()}
    return dict(pairs=pairs,summary=summarize(pairs),release=False)


if __name__=="__main__":
    result = compare({g:json.loads(Path("sharing-"+g+".json").read_bytes()) for g in "AB"},*sys.argv[1:])
    print(json.dumps(result["summary"],sort_keys=True))
    Path("sharing-review.json").write_text(json.dumps(result,sort_keys=True))
