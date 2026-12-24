"""Recompute delivery forecasts from eight independently sealed blocks."""
import json
from pathlib import Path
from statistics import median
import sys

from alarm_review import require,same
from bracket_plan import BLOCKS,METHODS,propose
from bracket_review import LABELS,POOLS,review,score,outcomes
from cut_review import fingerprint
from rollback_cross import ARMS

ROOT = Path(__file__).with_name("examples")
REV = "d1894b7f227c94fd5b9a1c8685cb946f3dea32fa"
RUN = "51476273372"
PIN = "2ba10393de1ce2819c86766be5472dab972f0ba7d920c9b67855e996fc22cb27"


def load():
    def read(stage):
        return json.loads((ROOT/f"bracket-{RUN}-{stage}.json").read_bytes())
    return dict(read("review"),early={b:read("before-"+b) for b in BLOCKS},
                later={b:read("future-"+b) for b in BLOCKS})


def replay(d,ray=None):
    require(d["rev"]==REV and d["key"]==RUN+"-1" and fingerprint(d)==PIN,"archive changed")
    r = review(d["early"],d["later"],REV,d["key"])
    require(same(r,d["decision"]),"different review")
    if ray:
        sys.path.insert(0,str(Path(ray).resolve()))
        from ray_ascend.cpu_pools import contrast
    for b,h in r["blocks"].items():
        require(same(propose(h["pre"]),h["choices"]),"changed proposer")
        if ray:
            for stage in (d["early"][b]["early"],d["later"][b]):
                mapping = stage["topology"]["siblings"]
                require(same(contrast(list(map(int,mapping)),mapping),stage["masks"]),"planner drift")
    return r


def sensitivity(blocks):
    # Counterfactual diagnostic. It must never replace the higher recorded control.
    counts = dict(pairs=0,drift=0,dependent=0,below_both=0,only_lower_feasible=0)
    affected = {m:[] for m in METHODS}
    for b,h in blocks.items():
        for a in ARMS:
            lo,hi = sorted(h["post"][a]["solo"])
            counts["pairs"] += 1
            counts["drift"] += 10*lo<9*hi
            outcomes_by_pool = outcomes(h,a)
            alternate = []
            for p,v in outcomes_by_pool.items():
                n = v["row"]["resident"]
                lower_ok = n>=60 and 10*n>=9*lo
                counts["below_both"] += not lower_ok
                counts["dependent"] += lower_ok and not v["covered"]
                if v["row"]["viable"] and lower_ok:
                    alternate.append(p)
            counts["only_lower_feasible"] += bool(alternate) and not any(v["met"] for v in outcomes_by_pool.values())
            for m,p in h["choices"][a].items():
                if h["fresh"] and p in alternate and not outcomes_by_pool[p]["met"]:
                    affected[m].append([b,a,p,lo,hi,outcomes_by_pool[p]["row"]["resident"]])
    return dict(counts,affected=affected)


def summarize(d,r):
    groups = r["blocks"]
    sites = {g:{m:score({b:h for b,h in groups.items() if b.startswith(g)},m) for m in METHODS} for g in LABELS}
    changes,drift,wrong,missed = [],[],[],[]
    lengths,extra,age = [],[],[]
    for b,h in groups.items():
        samples = d["early"][b]["early"]["samples"]
        age.append(h["age_ns"])
        lengths.append(h["budget_ns"])
        extra.append(sum(t["closed"]-t["opened"] for t in samples[1:3]))
        for a in ARMS:
            v = outcomes(h,a)
            ok = [k for k in POOLS if v[k]["met"]]
            pre = h["pre"][a]
            lo,hi = sorted(pre["solo"])
            if 10*lo<9*hi:
                drift.append([b,a,lo,hi,ok])
            for p in POOLS:
                first,last = pre[p]
                if first["viable"]!=last["viable"]:
                    changes.append([b,a,p,first["viable"],last["viable"]])
            for m,p in h["choices"][a].items():
                if p is None or not h["fresh"]:
                    if ok:
                        missed.append([b,a,m,ok])
                elif p not in ok:
                    wrong.append(dict(block=b,arm=a,method=m,pool=p,alternative=ok,
                                      early=[x["burst_ns"] for x in pre[p]],actual=v[p]))
    require(len(wrong)==sum(x["wrong"] for x in r["scores"].values())
            and len(missed)==sum(x["missed"] for x in r["scores"].values()),"error count")
    return dict(sensitivity=sensitivity(groups),scores=r["scores"],sites=sites,unstable=drift,changes=changes,wrong=wrong,missed=missed,
                min_age_ns=min(age),max_age_ns=max(age),median_probe_ns=median(lengths),
                median_extra_ns=median(extra),repeat=r["repeat"],release=False)


if __name__=="__main__":
    d = load()
    print(json.dumps(summarize(d,replay(d,*sys.argv[1:])),sort_keys=True))
