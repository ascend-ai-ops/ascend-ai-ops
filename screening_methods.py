"""Offline proposal search. No deployment interface. The only input to search is a prior full run."""
from itertools import combinations
import json
from pathlib import Path

from journey_review import audit as order_audit
from recovery_review import audit
from screening_review import study
from restart_review import require, same


def decisions(trajectory,plan):
    checked = 0
    last = plan["checks"][-1]
    accepted = True
    for n in plan["checks"]:
        checked += 1
        if not trajectory[n-1]:
            accepted = False
            if plan["stop"]:
                last = n
                break
    return accepted,last,checked


def score(plans,rows):
    result = []
    for plan in plans:
        reject = miss = updates = comparisons = 0
        for row in rows:
            require(len(row)==4 and all(type(v)==bool for v in row),"incomplete trajectory")
            passed,n,c = decisions(row,plan)
            miss += int(passed and not all(row))
            reject += int(not passed and all(row))
            updates += n
            comparisons += c
        # A single changed observation may revert before the following observation.
        gaps = [n for n in range(1,5) if n not in plan["checks"]]
        result.append(dict(plan=plan,miss=miss,reject=reject,updates=updates,
                           comparisons=comparisons,gaps=gaps))
    return result


def propose(rows):
    require(any(all(r) for r in rows) and any(not all(r) for r in rows),"degenerate history")
    pool = [dict(checks=list(t),stop=stop) for n in range(1,5)
            for t in combinations(range(1,5),n) for stop in (False,True)]
    proposals = score(pool,rows)
    def rank(r):
        return r["miss"],r["reject"],r["updates"],r["comparisons"]
    empirical = min(proposals,key=rank)
    guarded = min((p for p in proposals if not p["gaps"]),key=rank)
    return dict(searched=len(proposals),history=empirical,coverage=guarded,
                questions=[dict(change=n,hold=[j for j in range(1,5) if j!=n],write=False)
                           for n in empirical["gaps"]])


def compare(profile,observations):
    reference = profile["calibration"]
    require(len(reference)==4 and all(len(r)==4 for r in observations),"four steps")
    return [[same(a,b) for a,b in zip(reference,r)] for r in observations]


def development():
    folder = Path(__file__).with_name("examples")
    run = "51321754395"
    raw = (folder/f"journey-{run}.json").read_bytes()
    report = json.loads((folder/f"replacement-{run}.json").read_bytes())
    sites = [json.loads((folder/f"candidate-{i}-{run}.json").read_bytes()) for i in (1,2)]
    audit(raw,report,"02e4ac1c08007b6be5d1ef0bb2caf48713c09b22",run,
          report["anchor"],report["origin"],sites)
    return propose(compare(json.loads(raw)["replay_cpu"],[s["cpu"]["calibration"] for s in sites]))


def replay(order):
    # Build and freeze both policies before exposing any challenge to the scorers.
    chosen = development()
    require(order["run"]!="51321754395","source reused")
    order_audit(order,order["commit"],order["run"])
    experiment = order["screening"]
    proof = study(order["replay_cpu"]["calibration"],experiment)
    rows = compare(order["replay_cpu"],[pair["runs"]["full"]["rows"] for pair in experiment["pairs"]])
    plans = [chosen[name]["plan"] for name in ("history","coverage")]
    evaluated = score(plans,rows)
    accepted = [r["miss"]==r["reject"]==0 and not r["gaps"] for r in evaluated]
    require(evaluated[1]["updates"]==proof["costs"]["prefix"]["updates"],"different live method")
    return dict(development=chosen,observed=evaluated,passes_contract=accepted,release=False)


if __name__=="__main__":
    print(json.dumps(replay(json.loads(Path(__file__).with_name("examples").joinpath(
        "journey-51324507301.json").read_bytes())),indent=2))
