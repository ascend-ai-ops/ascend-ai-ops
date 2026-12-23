"""Measure where the time went for designated batches using the planned arrival clock."""
from statistics import median
from slot_protocol import ARMS, MS, SLO, design


def diagnose(report, key="rows"):
    rows = {arm:[] for arm in ARMS}
    for case,observed in zip(design(report["seed"],report["sample"]), report[key]):
        for trial in observed["trials"]:
            for i, (send,worker,start,done,_) in enumerate(trial["calls"]):
                if i%16:
                    continue
                due = trial["begin"]+case["due"][i]
                admission = trial["admissions"][i] if "admissions" in trial else send
                rows[trial["arm"]].append((done-due,admission-due,send-admission,start-send,done-start))
    def describe(series):
        late = [x for x in series if x[0]>SLO["priority_ms"]*MS]
        return dict(total=len(series),late=len(late),max_ms=round(max(x[0] for x in series)/MS,3),
                    late_median_ms={k:round(median(x[i] for x in late)/MS,3)
                                    for i,k in enumerate(("total","arrival","driver","submitted","compute"))}
                                    if late else {})
    return dict(all=describe(sum(rows.values(),[])),by_arm={k:describe(v) for k,v in rows.items()})


def dispatch_counts(raw,key):
    """One paired submission has two distinct logical completions, with one clock interval."""
    from collections import Counter
    from slot_review import need

    by_arm = {arm:dict(batches=0,calls=0,merged_calls=0,ordinary_late=0,
                       marked_late_25ms=0,max_ordinary_ns=0) for arm in ARMS}
    for case,sample in zip(design(raw["seed"],raw["sample"]),raw[key]):
        for trial in sample["trials"]:
            stats = by_arm[trial["arm"]]
            groups = Counter(tuple(c[:4]) for c in trial["calls"])
            need(max(groups.values())<=trial.get("merge_limit",1),"duplicate receipt")
            stats["calls"] += len(groups)
            stats["merged_calls"] += sum(n==2 for n in groups.values())
            stats["batches"] += len(trial["calls"])
            for i,call in enumerate(trial["calls"]):
                latency = call[3]-trial["begin"]-case["due"][i]
                late = int(latency>SLO["batch_ms"]*MS)
                if i%16:
                    stats["ordinary_late"] += late
                    stats["max_ordinary_ns"] = max(stats["max_ordinary_ns"],latency)
                else:
                    stats["marked_late_25ms"] += late
    return by_arm


def ordinary_review(a,b,report):
    """Additional diagnostic only. The sealed comparison remains unchanged."""
    from slot_review import need
    data = {}
    for raw in (a,b):
        sample = raw["sample"]
        rows = data[sample] = {}
        base = dispatch_counts(raw,"rows")
        test = dispatch_counts(raw,"priority_rows")
        for arm in ARMS:
            metrics = report["sites"][sample][arm]
            for item,mode in ((base[arm],"control"),(test[arm],"priority")):
                need(item["batches"]==item["calls"]+item["merged_calls"],"batch count")
                need(item["ordinary_late"]+item["marked_late_25ms"]==metrics[mode]["misses"],
                     "traffic accounting")
            need(base[arm]["batches"]==test[arm]["batches"] and not base[arm]["merged_calls"],
                 "changed control")
            rows[arm] = dict(control=base[arm],candidate=test[arm],
                             ordinary_regressed=test[arm]["ordinary_late"]>base[arm]["ordinary_late"])
    return data
