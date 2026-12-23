"""Equal-budget placement proposals. Fit only on completed 12-nice CPU experiments."""
import json
from pathlib import Path
import sys
import time

from alarm_review import require,same
from cpu_sharing import MODES
from cut_review import fingerprint
from sharing_repeat import audit,load,holdout
from controller_evidence import parent

GOAL = dict(parent="G1-protected-wait",target="G2-protected-training",approval="lab-fixture",
            minimum_steps=100,minimum_relative_pct=90,max_cost_pct=110,max_ns=20_000_000,
            step_change=6,deploy=False)
BUDGET = dict(training_windows=128,predictions=64,candidates=2,selected=1,
              cpu_limit_ns=2_000_000_000,test_windows=24,random_draws=3)
METHODS = ("P0","P1")


def prior():
    data = (load(),holdout())
    verdict = audit(*data)
    require(verdict["action"]=="keep-reference","unresolved parent review")
    return data


def policy(data,method):
    require(method in METHODS,"unknown proposer")
    candidates = {"nice":[],"both":[]}
    interactions = []
    for d in data:
        per_run = []
        for host in sorted(d["decision"]["pairs"]):
            groups = d["decision"]["pairs"][host]
            for arm in sorted(groups):
                for i in (0,1):
                    # Compare slopes in completed cohorts. No unobserved IDs enter the trial.
                    points = [groups[arm][m][i] for m in MODES]
                    vectors = [(len(w["protected"]),w["timely"],w["steps"]) for w in points]
                    per_run.append(vectors)
        require(len(per_run)==16,"development split")
        delta = [sum(b[j]-p[j]-n[j]+f[j] for f,p,n,b in per_run) for j in range(3)]
        interactions.append(delta)
        for f,p,n,b in per_run:
            # Scores use twice the interpolated values to keep all comparisons integral.
            candidates["nice"].append([x+y for x,y in zip(f,n)])
            pin = [(2*x+y-z) for x,y,z in zip(p,n,f)]
            if method=="P1" and delta[0]>0 and delta[1]>0:
                pin = [x+y for x,y in zip(p,b)]
            candidates["both"].append(pin)
    scores = {m:[sum(field) for field in zip(*rows)] for m,rows in candidates.items()}
    selected = max(scores,key=scores.get)
    require(sum(map(len,candidates.values()))==BUDGET["predictions"],"unequal budgets")
    return dict(scores_x2=scores,interaction=interactions,method=method,selection=selected,
                predictions=fingerprint(candidates),budget=BUDGET)


def seal(rev,key):
    data = prior()
    methods,times = {},{}
    for name in METHODS:
        begin = time.process_time_ns()
        methods[name] = policy(data,name)
        times[name] = time.process_time_ns()-begin
    return dict(rev=rev,key=key,goal=GOAL,methods=methods,cpu_ns=times,source=parent())


def verify(plan,rev,key,data):
    expected = {m:policy(data,m) for m in METHODS}
    times = plan["cpu_ns"]
    require(set(times)==set(METHODS) and all(type(v)==int and 0<v<=BUDGET["cpu_limit_ns"]
            for v in times.values()),"proposal resources")
    require(same(plan,dict(rev=rev,key=key,goal=GOAL,methods=expected,cpu_ns=times,source=parent())),
            "changed strategy or objective")
    require(GOAL["step_change"]==6 and len({v["selection"] for v in expected.values()})==2,
            "no contrast or attempted reuse of retired configuration")


if __name__=="__main__":
    proposal = seal(*sys.argv[1:])
    verify(proposal,*sys.argv[1:],prior())
    print(json.dumps(proposal["methods"],sort_keys=True))
    Path("proposal.json").write_text(json.dumps(proposal,sort_keys=True))
