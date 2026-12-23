"""Reconstruct all four arms and assess the observed serial work without assuming a cause."""
from collections import Counter
from itertools import product
import json
from pathlib import Path
import sys

from alarm_review import require,same
from clock_review import DEADLINE,END
from dispatch_restore import simultaneous
from dispatch_restore_review import replay as changed
from dispatch_review import replay as unchanged
from holdout_review import measure
from matrix_review import admission,CELLS
from proposal_replay import order
from retry_delivery import deliveries
from rollback_cross import ARMS,design,paired_plan


def capacity(items,work):
    require(len(work)==len(items)==240 and all(type(n)==int and n>0 for n in work),"CPU samples")
    cohort = {i for _,i,_,r in items if r}
    starts = {t for t,i,_,r in items if i in cohort and not r}
    require(len(cohort)==60 and len(starts)==1,"not one burst")
    costs = Counter()
    for (_,i,_,_),ns in zip(items,work):
        if i in cohort:
            costs[i] += ns
    spent,fit = 0,0
    for ns in sorted(costs.values()):
        spent += ns
        fit += int(spent<=DEADLINE)
    return dict(cpu_ns=spent,fit=fit)


def audit_window(w,arm,items,decision):
    records,log = w["records"],w["switches"]
    if arm in ("protected","fifo"):
        require(log==[],"switch in control")
        ordered = unchanged(items,w["dispatch"],records,arm)
    else:
        ordered = changed(items,w["dispatch"],records,log,arm,decision)
    metric = measure(w,ordered)
    d = deliveries(ordered,records)
    cap = capacity(ordered,w["work_ns"])
    require(sum(w["work_ns"])<=sum(b-a for _,a,b,_ in records) and d["unique"]==180
            and d["lost"]==60 and metric["matches"]==32,"CPU or delivery")
    last = w["start"]+max(records[-1][2],w["training"]["updates"][-1][1])
    missing = set(d["missing"])
    tenants = [sum(i%2==k and i not in missing for i in range(180)) for k in range(2)]
    return dict(**cap,steps=metric["steps"],tenants=tenants,
        timely=d["timely"],protected=d["protected"],retry=d["retried_on_time"],p95_ns=d["p95_ns"],
        switched_ns=[records[e["index"]][1]-e["tick"] for e in log]),last


def audit(r,rev,key,label,decision,*,decoder_pair=False):
    seed = r["seed"]
    rows = [[a,b+4,c+8,16] for a,b,c in product(range(4),range(4),range(8)) if (a+b+c)%4==0]
    require(r["key"]==key and r["commit"]==rev and r["label"]==label and same(r["decision"],decision)
            and r["auto_promote"] is False and type(seed)==int and 0<=seed<2**52
            and same(r["rows"],rows) and r["quota"]=="10000 10000" and r["cpus"]
            and r["limit"]==4*2**30 and r["gc_mode"]=="buffer" and r["admission"]==admission()
            and r["torch"]=="2.7.1+cpu" and r["ort"]=="1.22.1" and len(r["runs"])==32
            and len(r["host"])==64 and 32*END<r["end"]-r["begin"]<300_000_000_000,"deployment")
    items = simultaneous(seed)
    checkpoints = {}
    plan = paired_plan(seed) if decoder_pair else design(seed)
    pairs = {"/".join(cell):{a:[] for a in ARMS} for cell,_ in plan}
    require(len(pairs)==len(CELLS),"incomplete design")
    last = r["begin"]
    for (cell,arm),w in zip(plan,r["runs"]):
        model,engine = cell
        require((w["model"],w["engine"],w["arm"])==(model,engine,arm) and w["start"]>last,"assignment")
        for name,value in (("learner",w["initial"]),(model,w["checkpoint"])):
            require(value and checkpoints.setdefault(name,value)==value,"unpaired checkpoints")
        metrics,last = audit_window(w,arm,items,decision)
        pairs[model+"/"+engine][arm].append(metrics)
    require(last<r["end"],"incomplete run")
    if decoder_pair:
        require(checkpoints["decoder"]==checkpoints["last"],"decoder weights changed")
    else:
        require(checkpoints["decoder"]!=checkpoints["joint"],"model substitution")
    return pairs


def summarize(pairs):
    result = {}
    for cell,arms in pairs.items():
        require(set(arms)==set(ARMS) and all(len(a)==2 for a in arms.values()),"missing replication")
        base = arms["protected"]
        counts = [v["timely"] for v in base]
        summary = {}
        for arm,windows in arms.items():
            timely = [v["timely"] for v in windows]
            summary[arm] = dict(timely=timely,fit=[w["fit"] for w in windows],
                retry=[w["retry"] for w in windows],
                lost_protected=[len(set(a["protected"])-set(b["protected"])) for a,b in zip(base,windows)],
                tenant_loss=[any(x<y for x,y in zip(b["tenants"],a["tenants"])) for a,b in zip(base,windows)],
                learning_loss=[10*b["steps"]<9*a["steps"] for a,b in zip(base,windows)],
                below_both=max(timely)<min(counts),above_both=min(timely)>max(counts))
        result[cell] = summary
    return result


def compare(samples,rev,key):
    require(set(samples)=={"A","B"} and len({v["host"] for v in samples.values()})==2
            and len({v["seed"] for v in samples.values()})==2,"not independent jobs")
    decision = order()
    pairs = {g:audit(r,rev,key,g,decision) for g,r in samples.items()}
    return dict(summary={g:summarize(p) for g,p in pairs.items()},pairs=pairs,release=False)


if __name__=="__main__":
    result = compare({g:json.loads(Path("cross-"+g+".json").read_bytes()) for g in "AB"},*sys.argv[1:])
    print(json.dumps(result["summary"],sort_keys=True))
    Path("cross-review.json").write_text(json.dumps(result,sort_keys=True))
