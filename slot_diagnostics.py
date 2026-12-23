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
