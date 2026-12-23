"""A second, stricter reading of the same measurements. The first replies of retries are lost."""
from alarm_review import require,same
from clock_review import DEADLINE,END,p95
from command_review import compare
from holdout import schedule


def deliveries(items,records):
    require(len(items)==len(records) and len(items)>0,"missing calls")
    lost = {rid for _,rid,_,retry in items if retry}
    first,completed = {},{}
    for (due,rid,chunk,retry),(slot,start,end,_) in zip(items,records):
        require(due==slot and due<=start<end,"wrong delivery time")
        if retry:
            require(rid in first and first[rid][1]==chunk,"retry without original")
        else:
            require(rid not in first,"colliding original")
            first[rid] = (due,chunk)
            if rid in lost:
                continue
        require(rid not in completed,"second delivery")
        completed[rid] = end
    require(completed.keys()==first.keys(),"unresolved delivery")
    timely = {rid for rid,t in completed.items() if t<=min(END,first[rid][0]+DEADLINE)}
    return dict(unique=len(first),lost=len(lost),timely=len(timely),retried_on_time=len(timely&lost),
                protected=sorted(r for r in timely if r%5==0),
                missing=sorted(set(first)-timely),
                p95_ns=p95([t-first[rid][0] for rid,t in completed.items()]))


def audit(bundle,*,rotation=False):
    samples = bundle["samples"]
    decision = compare(samples,bundle["rev"],bundle["key"],rotation=rotation)
    require(same(decision,bundle["decision"]),"unverified runtime result")
    veto,results = [],{}
    for group,d in samples.items():
        items = schedule(d["seed"],"retry")
        pair = results[group] = {}
        for trial in d["trials"]:
            r = trial["receipt"]
            view = pair[r["mode"]] = {}
            for window in r["runs"]:
                name = window["model"]+"-"+window["engine"]
                stats = deliveries(items,window["records"])
                measured = decision["hosts"][group][r["mode"]]["metrics"][name]
                stats["overcount"] = measured["timely"]-stats["timely"]
                require(stats["overcount"]>=0 and stats["lost"]==60 and stats["unique"]==180,
                        "different workload or service credit")
                view[name] = stats
        for variant in (("reuse","native") if rotation else ("reuse",)):
            for name,a in pair["direct"].items():
                b = pair[variant][name]
                for reason,ok in [
                    ("protected delivery",set(a["protected"])<=set(b["protected"])),
                    ("customer deadline",b["timely"]>=a["timely"]),
                    ("retry deadline",b["retried_on_time"]>=a["retried_on_time"]),
                    ("customer p95",b["p95_ns"]<=DEADLINE)]:
                    if not ok:
                        veto.append([group,variant,name,reason] if rotation else [group,name,reason])
    return dict(deliveries=results,original_veto=decision["veto"],additional_veto=veto,
                retest=decision["retest"] and not veto,release=False)
