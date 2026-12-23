"""Independently replay eligibility, arrival identities, actual deliveries and both rollback decisions."""
from collections import Counter
from itertools import product
import json
from pathlib import Path
import sys

from alarm_review import require,same
from clock_review import END,DEADLINE
from command_evidence import load
from cut_review import fingerprint
from dispatch_policy import stream
from dispatch_proposal import generate,GOAL,BUDGET
from holdout import design
from holdout_review import measure
from matrix_review import admission,CELLS
from retry_delivery import deliveries


def verify_seal(seal,rev,key):
    _,dev = load()
    times = seal["proposal_ns"]
    require(set(times)=={"P0","P1"} and all(type(v)==int and 0<v<=BUDGET["max_cpu_ns"]
            for v in times.values()),"proposal budget")
    expected = {k:generate(dev,k) for k in times}
    require(same(seal,dict(rev=rev,run=key,development=dev["key"],goal=GOAL,
                          proposals=expected,proposal_ns=times)),"proposal changed")
    require(all(v["used"]==BUDGET["events"] for v in expected.values()),"unequal development budget")


def replay(items,trace,records,policy):
    require(len(items)==len(trace)==len(records),"missing arrivals")
    pending = set(range(len(items)))
    done = set()
    first = {rid:t for t,rid,_,retry in items if not retry}
    dispatched = []
    last = 0
    for (tick,idx),r in zip(trace,records):
        require(type(idx)==type(tick)==int and idx in pending and last<=tick<=r[1],
                "reused identity or clock")
        eligible = [i for i in pending if items[i][0]<=tick and
                    (not items[i][3] or items[i][1] in done)]
        def rank(i):
            _,rid,_,retry = items[i]
            return {"fifo":(i,),"retry":(int(not retry),i),
                    "deadline":(first[rid],i),"protected":(int(rid%5!=0),first[rid],i)}[policy]
        require(eligible and min(eligible,key=rank)==idx and items[idx][0]==r[0],
                "ineligible or misranked batch")
        pending.remove(idx)
        done.add(items[idx][1])
        dispatched.append(items[idx])
        last = r[2]
    return dispatched


def score(base,other):
    veto = []
    if set(base["protected"])-set(other["protected"]):
        veto.append("protected")
    if base["timely"]>other["timely"]:
        veto.append("delivery")
    if any(a>b for a,b in zip(base["tenants"],other["tenants"])):
        veto.append("tenant")
    if other["retried_on_time"]<base["retried_on_time"]:
        veto.append("retry")
    if other["steps"]*10<base["steps"]*9 or min(base["matches"],other["matches"])!=32:
        veto.append("learning")
    if other["p95_ns"]>DEADLINE:
        veto.append("deadline")
    if any(other[n]*10>base[n]*11 for n in ("elapsed","peak")):
        veto.append("cost")
    win = not veto and other["wait"]*10<=base["wait"]*9 and other["wait"]<base["wait"]
    return dict(veto=veto,win=win)


def review_draw(data,seal,label):
    seed = data["seed"]
    require(data["draw"]==label and data["rev"]==seal["rev"] and data["key"]==seal["run"]
            and data["selection"]==fingerprint(seal) and len(data["trials"])==9
            and type(seed)==int and 0<=seed<2**52,"wrong run, plan or sampling")
    rows = [[a,b+4,c+8,16] for a,b,c in product(range(4),range(4),range(8)) if (a+b+c)%4==0]
    checkpoints = {}
    previous = 0
    pairs = {}
    for j,group in enumerate(design(seed)):
        case = group["case"]
        items = stream(seed,case)
        for arm,trial in zip(group["order"],data["trials"][3*j:3*j+3]):
            policy = "fifo" if arm=="S0" else seal["proposals"][arm]["selection"]
            r = trial["receipt"]
            start,stop = trial["begin"],trial["stop"]
            require(trial["arm"]==arm and r["commit"]==seal["rev"] and r["policy"]==policy
                    and r["seed"]==seed and r["case"]==case and r["gc_mode"]=="buffer"
                    and r["auto_promote"] is False and r["torch"]=="2.7.1+cpu" and r["ort"]=="1.22.1"
                    and r["quota"]==str(group["quota"])+" 10000" and r["admission"]==admission()
                    and r["cpus"] and r["cpus"]==data["trials"][0]["receipt"]["cpus"]
                    and 0<trial["peak"]<=r["limit"]==4*2**30 and same(r["rows"],rows)
                    and previous<start<r["begin"]<r["end"]<stop and 4*END<=stop-start<=100_000_000_000
                    and len(r["runs"])==4,"bad assignment, runtime or budget")
            previous = stop
            last = r["begin"]
            for index,w in zip(group["cells"],r["runs"]):
                model,engine = CELLS[index]
                require((w["model"],w["engine"])==(model,engine) and w["start"]>last,"cell or clock")
                for name,value in (("learner",w["initial"]),(model,w["checkpoint"])):
                    require(value and checkpoints.setdefault(name,value)==value,"unpaired weights")
                records = w["records"]
                ordered = replay(items,w["dispatch"],records,policy)
                metric = measure(w,ordered)
                delivered = deliveries(ordered,records)
                last = w["start"]+max(records[-1][2],w["training"]["updates"][-1][1])
                require(last<r["end"],"container clock")
                missing = set(delivered["missing"])
                tenants = [sum(i%2==k and i not in missing for i in range(delivered["unique"])) for k in (0,1)]
                require(sum(tenants)==delivered["timely"],"tenant totals")
                pair = pairs.setdefault(case+"/"+model+"/"+engine,{})
                # Customer scores replace first-attempt production counts.
                pair[arm] = dict(metric,**delivered,tenants=tenants,
                                 produced=metric["timely"],elapsed=stop-start,peak=trial["peak"])
    require(len(pairs)==12 and checkpoints["joint"]!=checkpoints["decoder"],"missing cell")
    for row in pairs.values():
        row["votes"] = {k:score(row["S0"],row[k]) for k in ("P0","P1")}
    return pairs


def compare(samples,seal,rev,key):
    verify_seal(seal,rev,key)
    require(set(samples)=={"A","B"} and len({s["boot"] for s in samples.values()})==2
            and all(len(s["boot"])==64 for s in samples.values())
            and len({s["seed"] for s in samples.values()})==2,"unpaired draws")
    evidence = {g:review_draw(s,seal,g) for g,s in samples.items()}
    policies = {}
    for method in ("P0","P1"):
        draws = {}
        for label,pairs in evidence.items():
            votes = [p["votes"][method] for p in pairs.values()]
            draws[label] = dict(wins=sum(v["win"] for v in votes),
                                veto_windows=sum(bool(v["veto"]) for v in votes),
                                veto=dict(Counter(k for v in votes for k in v["veto"])))
        retain = any(d["veto_windows"] or d["wins"]<GOAL["required_wins_per_draw"] for d in draws.values())
        cost = seal["proposal_ns"][method]+sum(t["stop"]-t["begin"] for s in samples.values()
                                              for t in s["trials"] if t["arm"]==method)
        wins = sum(d["wins"] for d in draws.values())
        policies[method] = dict(draws=draws,policy=seal["proposals"][method]["selection"],
                                decision="restore-fifo" if retain else "repeat",wins=wins,windows=24,
                                charged_ns=cost,cost_per_win_ns=cost//wins if wins else None)
    a,b = policies["P0"],policies["P1"]
    diffs = [b["draws"][g]["wins"]-a["draws"][g]["wins"] for g in sorted(samples)]
    advance = (min(diffs)>0 and b["decision"]=="repeat" and b["charged_ns"]*10<=a["charged_ns"]*11)
    return dict(evidence=evidence,strategies=policies,paired_gain=diffs,
                proposer="repeat-P1" if advance else "retain-P0",release=False)


if __name__=="__main__":
    rev,key = sys.argv[1:]
    seal = json.loads(Path("selection.json").read_bytes())
    samples = {g:json.loads(Path(f"draw-{g}.json").read_bytes()) for g in ("A","B")}
    result = compare(samples,seal,rev,key)
    print(json.dumps({k:v for k,v in result.items() if k!="evidence"},sort_keys=True))
    Path("dispatch-review.json").write_text(json.dumps(result,sort_keys=True))
