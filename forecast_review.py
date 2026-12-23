"""Rebuild each prediction before examining that host's two later arrivals."""
import json
from pathlib import Path
import sys

from alarm_review import require,same
from clock_review import END,DEADLINE
from cut_review import fingerprint
from learning_draw import LABELS,layout
from learning_review import measurements
from proposal_replay import order
from rollback_cross import ARMS
from sharing_proposal import GOAL

RAY = "70430c68298bc43c6e74a2cb17ab822d151503eb"
MS = 1_000_000
CONTRACT = dict(workload="last-ort-rl-retry60/v1",window_ms=END//MS,
                minimum_steps=GOAL["minimum_steps"],batches=180,deadline_ns=DEADLINE,max_age_ms=180_000)


def allocation(data):
    receipt = data["trials"][0]["receipt"]
    w = receipt["runs"][0]
    return dict(host=data["host"],cpu=data["topology"],cpus=receipt["cpus"],quota=receipt["quota"],
                limit=receipt["limit"],checkpoint=w["checkpoint"],initial=w["initial"],key=data["key"],
                rev=data["rev"],ray=data["ray"],tenant="synthetic")


def features(data,decision):
    modes = layout(data["label"])[:2]
    group = measurements(data,modes,decision)
    stamps = {t["receipt"]["mode"]:t["stop"]//MS for t in data["trials"]}
    return {arm:dict(steps=values["training-only"][0]["steps"],observed_ms=stamps["free"],
                     training_ms=stamps["training-only"],mixed=values["free"][0]) for arm,values in group.items()}


def fits(row):
    return row["steps"]>=CONTRACT["minimum_steps"] and row["timely"]==180 and row["p95_ns"]<=DEADLINE


def check_batch(d,rev,key,label):
    require(d["rev"]==rev and d["key"]==key and d["ray"]==RAY and d["label"]==label
            and type(d["seed"])==int and 0<=d["seed"]<2**52 and len(d["host"])==64,"wrong assignment")
    require(d["topology"]["model"] and d["topology"]["threads"]>=len(d["trials"][0]["receipt"]["cpus"])
            and d["topology"]["cores"]>0,"missing CPU topology")


def check_forecast(ticket,decision,rev,key,label):
    d = ticket["early"]
    check_batch(d,rev,key,label)
    rows = features(d,decision)
    grant = ticket["forecast"]
    require(grant["source"]==fingerprint(d) and grant["release"] is False
            and same(CONTRACT,grant["contract"]) and set(grant["arms"])==set(ARMS),"invalid precommit")
    tick = grant["issued_ns"]
    require(type(tick)==int and tick>d["trials"][-1]["stop"],"forecast before evidence")
    for arm,x in rows.items():
        b = x["mixed"]
        scope = fingerprint([CONTRACT,dict(allocation(d),arm=arm)])
        req = dict(scope=scope,steps=b["steps"],observed_ms=x["observed_ms"],batches=180,
                   timely=b["timely"],p95_ns=b["p95_ns"])
        reason = ("training_shortfall" if b["steps"]<CONTRACT["minimum_steps"] else
                  "joint_fit" if fits(b) else "service_shortfall")
        expected = dict(solo=x["steps"]>=CONTRACT["minimum_steps"],sample=req,
                        joint=dict(reason=reason,candidate=fits(b),execution_authorized=False))
        require(same(expected,grant["arms"][arm]),"inconsistent forecast")
    return grant


def judge(ticket,later,decision,rev,key,label):
    grant = check_forecast(ticket,decision,rev,key,label)
    early = ticket["early"]
    require(later["sealed"]==fingerprint(ticket) and len(later["draws"])==2,"different forecast")
    prev = grant["issued_ns"]
    end = (early["trials"][0]["stop"]//MS+CONTRACT["max_age_ms"])*MS
    outcomes = []
    for i,d in enumerate(later["draws"]):
        check_batch(d,rev,key,label)
        require(same(allocation(early),allocation(d)),"changed workload or resources")
        group = measurements(d,["free"],decision)
        t, = d["trials"]
        require(prev<d["sampled_ns"]<t["start"]<t["stop"]<end,"stale or out-of-order observation")
        prev = t["stop"]
        for arm,v in group.items():
            row, = v["free"]
            pred = grant["arms"][arm]
            outcomes.append(dict(arm=arm,draw=i,solo=pred["solo"],joint=pred["joint"]["candidate"],
                                 met=fits(row),steps=row["steps"],late=180-row["timely"],
                                 protected_late=36-len(row["protected"]),p95_ns=row["p95_ns"]))
    require(len(outcomes)==8,"missing predictions")
    return outcomes


def score(rows,mode):
    return dict(accepted=sum(x[mode] for x in rows),met=sum(x[mode] and x["met"] for x in rows),
                wrong=sum(x[mode] and not x["met"] for x in rows),
                missed=sum(not x[mode] and x["met"] for x in rows),
                protected_late=sum(x["protected_late"] for x in rows if x[mode]))


def verdict(hosts):
    rows = [x for group in hosts.values() for x in group]
    totals = {m:score(rows,m) for m in ("solo","joint")}
    a,b = totals["solo"],totals["joint"]
    # A candidate may request another experiment only if no host regresses.
    better = b["wrong"]<a["wrong"] and b["met"]>0 and b["wrong"]==0 and b["protected_late"]==0
    for group in hosts.values():
        old,new = score(group,"solo"),score(group,"joint")
        better &= new["missed"]<=old["missed"] and new["wrong"]<=old["wrong"]
    return dict(totals=totals,hosts=hosts,action="retest-joint" if better else "withhold",release=False)


def compare(early,later,rev,key):
    require(set(early)==set(later)==set(LABELS),"incomplete jobs")
    require(len({t["early"]["host"] for t in early.values()})==4,"reused host")
    seeds = [s["seed"] for g in LABELS for s in (early[g]["early"],*later[g]["draws"])]
    require(len(set(seeds))==len(seeds)==12,"reused seed")
    decision = order()
    return verdict({g:judge(early[g],later[g],decision,rev,key,g) for g in LABELS})


if __name__=="__main__":
    def read(stage):
        return {g:json.loads(Path(stage+"-"+g+".json").read_bytes()) for g in LABELS}
    report = compare(read("before"),read("future"),*sys.argv[1:])
    print(json.dumps(report["totals"]),report["action"])
    Path("forecast-review.json").write_text(json.dumps(report,sort_keys=True))
