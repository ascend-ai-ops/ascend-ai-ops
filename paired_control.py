"""Same-config noise, model work and adapter work. No promotion from calibration."""
import json
from pathlib import Path
from statistics import median
import sys

from alarm_review import require
from command_review import CONTROL,compare
from holdout import schedule
from retry_delivery import deliveries


def partition(events,model_ns):
    costs = iter(model_ns)
    hits,misses,calls = [],[],[]
    for _,origin,_,cpu in events:
        if origin>=0:
            hits.append(cpu)
        else:
            cost = next(costs,None)
            require(type(cost)==int and 0<cost<=cpu,"unmatched model invocation")
            calls.append(cost)
            misses.append(cpu-cost)
    require(len(calls)==len(model_ns) and len(calls)>0,"unexpected invocation")
    return dict(hit_ns=sum(hits),hit_count=len(hits),miss_extra_ns=sum(misses),
                model_ns=sum(calls),calls=len(calls),median_call_ns=median(calls),
                median_hit_ns=median(hits) if hits else 0,median_extra_ns=median(misses))


def audit(samples,rev,key):
    base = compare(samples,rev,key,control=True)["hosts"]
    reports = {}
    for group,d in samples.items():
        items = schedule(d["seed"],"retry")
        cells = reports[group] = {}
        for trial in d["trials"]:
            r = trial["receipt"]
            mode = r["mode"]
            require(len(r["model_ns"])==4,"missing call costs")
            for w,trace,inner in zip(r["runs"],r["events"],r["model_ns"]):
                cell = w["model"]+"-"+w["engine"]
                m = base[group][mode]["metrics"][cell]
                detail = partition(trace,inner)
                require(detail["calls"]==m["calls"] and
                        detail["hit_ns"]+detail["miss_extra_ns"]+detail["model_ns"]==m["thread_ns"],
                        "processor time did not reconcile")
                delivered = deliveries(items,w["records"])
                cells.setdefault(cell,{})[mode] = dict(**detail,cpu=m["thread_ns"],
                    timely=delivered["timely"],protected=delivered["protected"],
                    steps=m["steps"],matches=m["matches"],p95=delivered["p95_ns"])
        for row in cells.values():
            a,b,c = [row[k] for k in ("direct","again","native")]
            low,high = sorted((a["cpu"],b["cpu"]))
            row.update(spread_pct=round(100*(high-low)/low,3),
                       below_both=c["cpu"]*10<=low*9,
                       changes_decision=(c["cpu"]*10<=low*9)!=(c["cpu"]*10<=high*9))
    all_rows = [r for cells in reports.values() for r in cells.values()]
    return dict(hosts=reports,pairs=len(all_rows),noise_over_ten=sum(r["spread_pct"]>=10 for r in all_rows),
                robust_cpu=sum(r["below_both"] for r in all_rows),
                reversals=sum(r["changes_decision"] for r in all_rows),release=False)


if __name__=="__main__":
    rev,key = sys.argv[1:]
    result = audit({g:json.loads(Path(f"commands-{g}.json").read_bytes()) for g in CONTROL},rev,key)
    print(json.dumps({k:v for k,v in result.items() if k!="hosts"}))
    Path("control-review.json").write_text(json.dumps(result,sort_keys=True))
