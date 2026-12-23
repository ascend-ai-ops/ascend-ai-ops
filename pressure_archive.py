"""Replay fixed development and witness-enabled holdout evidence without a live service."""
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

from delivery_pressure import ARMS,SITES
from handoff_archive import replay
from handoff_interruption import audit,sample
from handoff_review import source_review,compare
from pressure_methods import EVALUATION,METHODS,TARGETS,TRAIN,propose,evaluate,safety,score
from slot_review import need

DEV = (TRAIN,"8e5a33a983228ea82d7ce57a64b97b130a338dd8","f8c5aa830654b06fd672407bf30b09dd0f7ba10c703f0fba47fdfb311ab4f7e5")
TEST = ("51383318094",EVALUATION,"8694d41ac7c0f2d73053dd11aa2bced55feee6809df7ca9c9961e4f56ba66bfc")


def capture(record,profile):
    return replay(*record,grant_fn=partial(source_review,paired=profile),review=partial(compare,paired=profile))


def interruptions():
    raw = Path(__file__).with_name("examples").joinpath("interruption-"+TEST[0]+".json").read_bytes()
    need(sha256(raw).hexdigest()=="7f3f404414071b7ded4d52b9f7d018f566c92cc551b713914c20bad620b1506a","changed crash trace")
    return audit(json.loads(raw),*sample())


def summary(report):
    results = {}
    for site in SITES:
        outcome = report["reviews"][site]
        results[site] = dict(status=outcome["status"],reasons=outcome["reasons"])
        for name in ARMS:
            a = outcome["results"][name]
            results[site][name] = dict(timely=a["timely"],priority_missed=a["priority_missed"],
                                        ordinary_missed=a["ordinary_missed"],diverted=a["diverted"],
                                        train_late=a["train_late"],queue16_us=a["queue16_ns"]//12000)
    return dict(sites=results,totals=report["totals"],original_misses=report["original_misses"],
                recovered=report["recovered"],billable=report["billable"],retries=report["retries"])


def compare_target(proposals,holdout,method):
    old,new = [proposals[target+"/"+method]["selected"] for target in TARGETS]
    delta = score(holdout,new,TARGETS[1],"raw")-score(holdout,old,TARGETS[1],"raw")
    reasons = sorted(set(safety(holdout,new,"shared")+safety(holdout,new,old)))
    if new==old:
        reasons.append("unchanged action")
    if delta<=0 or score(holdout,new,TARGETS[1],"raw")<=0:
        reasons.append("no strict gain")
    return dict(old=old,new=new,delta=delta,reasons=reasons,restore=TARGETS[0],release=False)


def study():
    _,a,_,b,dev = capture(DEV,"pressure")
    choices = propose(dev)
    _,c,_,d,test = capture(TEST,"confirmed")
    # Boot IDs are deliberately run-scoped, so they cannot identify a machine across runs.
    need(a["seed"]!=c["seed"] and a["runtime"]==c["runtime"] and
         b["runtime"]==d["runtime"] and a["quota"]==c["quota"],"unmatched holdout")
    return dict(development=summary(dev),holdout=summary(test),choices=choices,
                evaluations=evaluate(choices,test),interruptions=interruptions(),
                targets={m:compare_target(choices,test,m) for m in METHODS},release=False)


if __name__=="__main__":
    print(json.dumps(study(),indent=2))
