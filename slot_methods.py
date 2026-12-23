"""Compare selection methods with equal observations and an external, fixed service contract."""
from itertools import product
import json
from pathlib import Path

from slot_protocol import ARMS, MS, SLO, SPAN, REGIMES, sha
from slot_review import audit, compare, need

OPTIONS = list(product(ARMS,repeat=2))
CONTROL = ("reserve","reserve")
GOALS = ("delivery","occupancy")
METHODS = ("mean","worst_regime")


def choose(pair,notice):
    # The three long-notice cases cannot be distinguished by the scheduler in advance.
    return pair[int(notice>=350*MS)]


def cost(row,goal):
    # Loss per million scheduled batches. Full-window replica occupancy costs 1 percentage point.
    return (row["miss"]*1_000_000//row["offered"]+
            (row["active_ns"]*10_000//SPAN if goal=="occupancy" else 0))


def summarize(rows,pair,goal):
    losses = {name:[] for name in REGIMES}
    failed = [0,0,0]
    for group,samples in rows:
        name = choose(pair,210*MS if group=="short" else 650*MS)
        r = samples[name]
        losses[group].append(cost(r,goal))
        failed[0] += r["priority"]
        failed[1] += int(r["wait"]>SLO["train_wait_ms"]*MS)
        failed[2] += SLO["updates"]-r["updates"]
    means = [sum(v)//len(v) for v in losses.values()]
    return dict(loss=sum(means)//4,worst=max(means),breaches=failed)


def search(rows,goal,method):
    board = [summarize(rows,pair,goal) for pair in OPTIONS]
    def key(i):
        score = board[i]
        risks = [score["loss"],score["worst"]]
        if method=="worst_regime":
            risks.reverse()
        return (*score["breaches"],*risks,OPTIONS[i]!=CONTROL,i)
    top = min(range(len(OPTIONS)),key=key)
    return dict(proposal=list(OPTIONS[top]),score=board[top],searched=len(board),
                board=sha(board),stable=list(CONTROL))


def freeze(base,development,runs,runs_rows):
    return dict(schema=1,development=development,trial=sha(base),samples=runs,
                objective=dict(delivery="miss_ppm",occupancy="miss_ppm+10000*replica_ns/window_ns"),
                notice_boundary_ms=350,reference=list(CONTROL),release=False,
                rules={g:{m:search(runs_rows,g,m) for m in METHODS} for g in GOALS})


def proposal(seal):
    from slot_archive import development
    origin,a,b,_ = development()
    need(origin["run"]!=seal["run"],"development reused")
    return freeze(seal,origin["run"],[sha(a),sha(b)],audit(a,origin,"a")+audit(b,origin,"b"))


def verdict(samples,plans):
    # No raw request counts are pooled across machines. Require both sites to agree.
    def comparison(left,right,goal):
        pairs = []
        for group in samples:
            old = summarize(group,right,goal)
            new = summarize(group,left,goal)
            pairs.append(dict(control=old,candidate=new))
        clean = all(not any(r["candidate"]["breaches"]) for r in pairs)
        better = all(r["candidate"]["loss"]<r["control"]["loss"] and
                     r["candidate"]["worst"]<=r["control"]["worst"] for r in pairs)
        result = "same" if left==right else "reject"
        if clean and better:
            result = "review"
        return dict(sites=pairs,decision=result,rollback=list(right))
    ref = plans["reference"]
    tests = {}
    for goal in GOALS:
        simple,robust = [plans["rules"][goal][method]["proposal"] for method in METHODS]
        tests[goal] = dict(strategies={m:comparison(rule,ref,goal)
                    for m,rule in zip(METHODS,[simple,robust])},
                    method=comparison(robust,simple,goal))
    # A strategic change must improve its own score without spending extra deadline misses.
    targets = {}
    for m in METHODS:
        original,adjusted = [plans["rules"][g][m]["proposal"] for g in GOALS]
        check = comparison(adjusted,original,"occupancy")
        service = comparison(adjusted,original,"delivery")
        if any(x["candidate"]["loss"]>x["control"]["loss"] for x in service["sites"]):
            check["decision"] = "reject"
        targets[m] = dict(change=check,delivery=service["sites"],rollback="delivery")
    return dict(execution=tests,objectives=targets,prior_method="mean",release=False)


def evaluate(a,b,seal,fixed,commit,run):
    totals = compare(a,b,seal,commit,run)
    need(fixed==proposal(seal),"strategies were not frozen")
    for raw in (a,b):
        need(raw["plans"]==sha(fixed),"wrong proposals")
    from slot_archive import development
    _,x,y,_ = development()
    need(len({s["seed"] for s in (a,b,x,y)})==4,"recycled holdout")
    report = verdict([audit(a,seal,"a"),audit(b,seal,"b")],fixed)
    return dict(totals=totals,review=report)


if __name__=="__main__":
    path = Path("slot-seal.json")
    seal = json.loads(path.read_bytes())
    fixed = proposal(seal)
    path.write_text(json.dumps(dict(seal,fixed=fixed,merge_limit=2),sort_keys=True)+"\n")
    print(json.dumps(fixed,indent=2))
