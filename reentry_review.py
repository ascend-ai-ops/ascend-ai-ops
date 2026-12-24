"""Check the queued verification, observed handoff and shutdown against the original order."""
import json
from pathlib import Path
import re
import sys

from alarm_review import require,same
from inflight_review import audit as inspect
from lease_ledger import SCOPE
from order_planning import stable
from returned_slot_review import check_point,check_model,measure


def clocks(row,mode):
    steps = row["slice"]["steps"]
    seen = row["slice"]["seen"]
    require(4<=len(steps)<=16 and (mode=="update" or len(steps)==16),"invalid slice")
    last = row["held"]["end"]
    for a,b in steps:
        require(last<a<b<=seen,"step time")
        last = b
    require(steps[3][1]<row["arrival"]<row["submitted"]<row["stop"]<=seen,
            "request or withdrawal time")
    return dict(steps=len(steps),after_stop=sum(a>=row["stop"] for a,b in steps),
                finished_after_stop=sum(b>row["stop"] for a,b in steps),
                arrived_during=row["arrival"]<steps[-1][1],stop_wait_ns=seen-row["stop"])


def audit(d,rev,run,site):
    report = inspect(d,rev,run,"parallel")
    x = d["reentry"]
    require(site in ("A","B") and x["site"]==site and x["host"]==d["state_audit"]["machine"]["boot"]
            and x["release"] is False and len(x["rounds"])==2,"wrong experiment")
    modes = ("slice","update") if site=="A" else ("update","slice")
    results = {}
    last = d["planning"]["track"][-1]["end"]
    for i,(r,m) in enumerate(zip(x["rounds"],modes)):
        w,s,c = r["worker"],r["slice"],r["customer"]
        if i:
            require(last<x["fresh"][0]["at"] and stable(x["fresh"],r["start"],start_epoch=9),
                    "stale second observation")
            last = x["fresh"][-1]["at"]
        else:
            require(stable(d["planning"]["readings"],r["start"]),"stale first observation")
        require(r["method"]==m and len(r["scope"])==6 and r["scope"][:5]==[*SCOPE,run,5,m]
                and re.fullmatch("[0-9a-f]{32}",r["scope"][-1]) and same(r["scope"],c["scope"])
                and same(r["before"],d["steps"]) and same(r["after"],d["steps"])
                and r["policy"]==["v1",1,"auto",5,0] and r["free"]==[1,0,0],"unexpected order")
        require(w["pid"]!=c["pid"] and all(p.isdigit() and p not in d["owners"] for p in [w["pid"],c["pid"]]),
                "owner collision")
        check_point(r["held"],7+4*i,0)
        check_point(r["returned"],8+4*i,1)
        check_model(w["initial"],1)
        values = clocks(r,m)
        check_model(s["model"],values["steps"]+1)
        require(s["denial"]=="denied" and w["initial"]["digest"]!=s["model"]["digest"]
                and same(c["model"],d["restored"]),"progress or verification mismatch")
        require(last<r["start"]<w["start"]<r["held"]["start"] and
                s["seen"]<s["end"]<w["expires"]<=w["start"]+15_000_000_000
                and s["end"]<r["kill"]<c["start"]<c["warm"]<c["end"]<r["receipt"]
                <r["returned"]["start"]<r["returned"]["end"]<d["stop_ns"],"inconsistent handoff")
        last = r["returned"]["end"]
        results[m] = dict(values,request_ns=r["stop"]-r["arrival"],retire_ns=r["kill"]-s["seen"],
                          handoff_ns=c["start"]-r["kill"],warm_ns=c["warm"]-c["start"],
                          completion_ns=r["receipt"]-r["arrival"],confirmed_ns=last-r["arrival"],
                          service=measure(d,r["arrival"],r["receipt"]))
    return dict(site=site,methods=results,alarm_ns=report["alarm_ns"],late=report["late"],
                billing=report["billing"],charged=report["training_units"],release=False)


if __name__=="__main__":
    result = audit(json.loads(Path(sys.argv[1]).read_bytes()),*sys.argv[2:])
    print(json.dumps(result,sort_keys=True))
    require(result["late"]==0,"alarm deadline")
