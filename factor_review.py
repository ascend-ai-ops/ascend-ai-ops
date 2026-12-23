"""Independent recomputation over arrivals, Ray timestamps and checkpoint receipts."""
from collections import Counter
import json
from pathlib import Path
import sys

from factor_protocol import ARMS,CELLS,MODES,SHAPES,blocks,flags,seal
from slot_protocol import MS,SLO,sha
from slot_review import header,need,one,verify_queue


def measure(trial,case,base):
    mode = trial["mode"]
    f = flags(mode)
    need(trial["arm"]==case["arm"] and trial["prioritize"] is f["prioritize"]
         and ("admissions" in trial)==f["bounded"]
         and trial.get("merge_limit",1)==(2 if f["merge"] else 1),"treatment")
    stats = one(case,trial,base)
    calls = trial["calls"]
    groups = Counter(tuple(x[:4]) for x in calls)
    need(max(groups.values())<=(2 if f["merge"] else 1),"unexpected joint completion")
    marked = [calls[i][3]-trial["begin"]-case["due"][i] for i in range(0,len(calls),16)]
    return dict(offered=len(calls),marked=len(marked),miss=stats["miss"],
                ordinary=stats["miss"]-sum(t>SLO["batch_ms"]*MS for t in marked),
                priority=stats["priority"],worst_marked=max(marked),
                wait=stats["wait"],late=int(stats["wait"]>SLO["train_wait_ms"]*MS),
                updates=stats["updates"],occupied=stats["active_ns"],
                merged=len(calls)-len(groups),overtakes=verify_queue(trial) if f["bounded"] else 0)


def audit(raw,fixed,sample):
    base = header(raw,fixed,sample)
    cases = list(blocks(raw["seed"],sample))
    need(len(cases)==len(raw["rows"])==16,"incomplete blocks")
    previous = 0
    results = []
    for case,block in zip(cases,raw["rows"]):
        trials = block["trials"]
        need(block["input"]==sha(case) and [t["mode"] for t in trials]==case["order"],"unmatched block")
        need(len({sha(t["training"]["result"]) for t in trials})==1,"training quality drift")
        cells = {}
        for row in trials:
            need(previous<row["begin"],"overlap or changed sequence")
            cells[row["mode"]] = measure(row,case,base)
            previous = row["finish"]
        results.append(dict(arm=case["arm"],shape=case["shape"],scenario=case["scenario"],cells=cells))
    return results


def summarize(records,mode):
    cells = [r["cells"][mode] for r in records]
    need(len(cells)==4,"missing training return")
    return {key:(max if key in ("wait","worst_marked") else sum)(c[key] for c in cells)
            for key in cells[0]}


def effects(cells,metric):
    b,p,m,t = [cells[mode][metric] for mode in CELLS]
    return dict(bound=b-cells["raw"][metric],priority=p-b,merge=m-b,
                priority_after_merge=t-m,merge_after_priority=t-p,interaction=t-m-p+b)


def decide(groups,mode):
    reasons = []
    gain = False
    for sample,shapes in groups.items():
        for shape,rows in shapes.items():
            base,candidate = rows["raw"],rows[mode]
            key = sample+"/"+shape+"/"
            if candidate["priority"]:
                reasons.append(key+"priority")
            if candidate["late"] or candidate["updates"]!=4*SLO["updates"]:
                reasons.append(key+"training")
            for metric in ("ordinary","miss"):
                if candidate[metric]>base[metric]:
                    reasons.append(key+metric)
            gain |= any(candidate[k]<base[k] for k in ("priority","miss","ordinary"))
        for flag,metric in (("prioritize","overtakes"),("merge","merged")):
            if flags(mode)[flag] and not any(table[mode][metric] for table in shapes.values()):
                reasons.append(sample+"/unobserved/"+metric)
    if not gain:
        reasons.append("no gain")
    return dict(status="reject" if reasons else "review",reasons=reasons,rollback="raw")


def compare(a,b,fixed,commit,run,plan=None):
    expected = seal(commit,run)
    if plan is not None:
        expected["plan"] = plan
    need(sha(fixed)==sha(expected) and a["seed"]!=b["seed"],"seal or duplicate input")
    records = {s:audit(raw,fixed,s) for s,raw in (("a",a),("b",b))}
    result = {}
    for arm in ARMS:
        groups = {}
        deltas = {}
        for sample,rows in records.items():
            groups[sample] = {}
            for shape in SHAPES:
                subset = [r for r in rows if r["shape"]==shape and r["arm"]==arm]
                cells = {mode:summarize(subset,mode) for mode in MODES}
                groups[sample][shape] = cells
                deltas[sample+"/"+shape] = {metric:effects(cells,metric)
                                            for metric in ("ordinary","priority","miss")}
        result[arm] = dict(groups=groups,effects=deltas,decisions={m:decide(groups,m) for m in CELLS})
    return dict(windows=sum(len(v) for v in records.values())*len(MODES),arms=result,release=False)


if __name__=="__main__":
    def read(name):
        return json.loads(Path("slot-"+name+".json").read_bytes())
    result = compare(read("a"),read("b"),read("seal"),*sys.argv[1:])
    print(json.dumps(result,indent=2))
