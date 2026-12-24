"""Find counterexamples to a minimum single-observation deadline margin.

No threshold selection or admission. The output is a retrospective witness.
"""
import json

from alarm_review import require
from clock_review import DEADLINE,END
from dispatch_restore import simultaneous
from proposal_replay import order
from retry_delivery import deliveries
from rollback_cross_review import changed,unchanged
from topology_evidence import load,replay
from topology_review import METHODS,cleared,sequence


def margins(items,records):
    checked = deliveries(items,records)
    first = {rid:t for t,rid,_,retry in items if not retry}
    # A retry's first reply is lost. Only the final reply counts, but time starts at original arrival.
    end = {rid:b for (_,rid,_,_),(_,_,b,_) in zip(items,records)}
    remaining = {k:min(t+DEADLINE,END)-end[k] for k,t in first.items()}
    require(sorted(k for k,v in remaining.items() if v<0)==checked["missing"],"inconsistent slack")
    return dict(all_ns=min(remaining.values()),protected_ns=min(v for k,v in remaining.items() if k%5==0))


def window_order(w,items,decision):
    arm,records = w["arm"],w["records"]
    if arm in ("protected","fifo"):
        ordered = unchanged(items,w["dispatch"],records,arm)
    else:
        ordered = changed(items,w["dispatch"],records,w["switches"],arm,decision)
    return ordered


def read(d,held,decision):
    result = {}
    items = simultaneous(d["seed"])
    for (layout,pool),sample in zip(sequence(d["label"],held),d["samples"]):
        if pool=="solo":
            continue
        for w in sample["receipt"]["runs"]:
            ordered = window_order(w,items,decision)
            result[layout,pool,w["arm"]] = margins(ordered,w["records"])
    require(len(result)==16,"missing candidate")
    return result


def witness(rows):
    correct = [r for r in rows if r["met"]]
    wrong = [r for r in rows if not r["met"]]
    if not correct or not wrong:
        return None
    def worst(row):
        return row["before"]["all_ns"]
    best_wrong,best_correct = max(wrong,key=worst),max(correct,key=worst)
    if worst(best_wrong)<worst(best_correct):
        return None
    return dict(wrong=best_wrong,correct=best_correct)


def report(d):
    result = replay(d)
    decision = order()
    accepted = {m:[] for m in METHODS}
    for label,h in result["hosts"].items():
        if not h["fresh"]:
            continue
        pre = read(d["early"][label]["early"],False,decision)
        post = read(d["later"][label],True,decision)
        for key,before in pre.items():
            layout,pool,arm = key
            actual = h["actual"][layout][arm]
            require((post[key]["all_ns"]<0)==bool(actual[pool]["late"])
                    and (post[key]["protected_ns"]<0)==bool(actual[pool]["protected_late"]),"delivery drift")
            for m,accept in h["predicted"][layout][arm][pool].items():
                if accept:
                    require(before["all_ns"]>=0,"original choice missed deadline")
                    met = actual[pool]["viable"] and cleared(actual,pool,"solo")
                    accepted[m].append(dict(host=label,layout=layout,pool=pool,arm=arm,
                                            before=before,after=post[key],met=met))
    for m,rows in accepted.items():
        score = result["scores"][m]
        require(len(rows)==score["accepted"] and sum(r["met"] for r in rows)==score["good"],"decision drift")
    return dict(witnesses={m:witness(rows) for m,rows in accepted.items()},release=False)


if __name__=="__main__":
    print(json.dumps(report(load()),sort_keys=True))
