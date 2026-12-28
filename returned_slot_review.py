"""Independent review of the live outage, training handover and disposable slot work."""
import json
from math import ceil
from pathlib import Path
import re
import sys

from alarm_review import require,same
from inflight_review import audit as check_order
from lease_ledger import SCOPE


def measure(d,start,end,*,budget_ns=20_000_000):
    # Use arrivals, even when a reply was delayed beyond the end of the slice.
    delays = sorted(r[6]-r[2] for r in d["api"] if start<=r[2]<end)
    require(delays,"no ordinary traffic")
    return dict(calls=len(delays),p95_ns=delays[ceil(len(delays)*.95)-1],max_ns=delays[-1],
                late=sum(v>budget_ns for v in delays))


def check_point(p,epoch,n):
    require(p["epoch"]==[epoch] and p["up"]==[1] and p["online"]==[0]
            and p["training"]==[n] and p["free"]==[1+n,n,0] and 0<p["end"]-p["start"]<10**10,
            "monitor and Ray diverged")


def check_model(r,version):
    require(r["version"]==version and re.fullmatch("[a-f0-9]{64}",r["digest"]) and
            0<=r["expected_reward"]<=1 and 0<=r["exact_matches"]<=32,"bad trial model")


def audit(d,rev,run,site):
    order = check_order(d,rev,run,"parallel")
    x = d["slot_trial"]
    who = x["worker"]
    require(site in ("A","B") and site==x["site"] and re.fullmatch("[a-f0-9]{64}",x["host"])
            and len(x["scope"])==5 and x["scope"][:4]==[*SCOPE,run,5]
            and re.fullmatch("[a-f0-9]{32}",x["scope"][4]) and x["release"] is False
            and x["policy"]==["v1",1,"auto",5,0] and who["pid"].isdigit() and who["pid"] not in d["owners"]
            and same(x["before"],d["steps"]) and same(x["after"],d["steps"]),"crossed order")
    check_point(x["held"],7,0)
    check_point(x["returned"],8,1)
    final = d["planning"]["track"][-1]
    require(final["steady"] and final["end"]<x["start"]<who["at"]<x["held"]["start"]
            and x["start"]-d["planning"]["readings"][-1]["at"]<10**9
            and x["held"]["end"]<x["idle_start"] and len(x["slices"])==5,"invalid launch")
    check_model(who["initial"],1)
    digests = {who["initial"]["digest"]}
    last = x["idle_start"]
    cpu = 0
    for i,r in enumerate(x["slices"]):
        require(r["index"]==i and r["version"]==1+i*16 and r["state"]=="claimed"
                and last<r["start"] and len(r["steps"])==16 and r["cpu_ns"]>0,"wrong slice")
        cpu += r["cpu_ns"]
        last = r["start"]
        for a,b in r["steps"]:
            require(last<=a<b<r["end"],"out of order sample")
            last = b
        last = r["end"]
        check_model(r["evaluation"],17+i*16)
        digests.add(r["evaluation"]["digest"])
        if not i:
            last = x["duplicate"]["end"]
    for key,index,prior in (("duplicate",0,x["slices"][0]),("late",5,x["slices"][-1])):
        v = x[key]
        require(prior["end"]<v["start"]<v["end"] and v["index"]==index and v["steps"]==[]
                and v["state"]=="denied" and v["version"]==prior["evaluation"]["version"]
                and same(v["evaluation"],prior["evaluation"]),"denied work advanced")
    t0,t1 = x["slices"][0]["start"],x["slices"][-1]["end"]
    require(len(digests)==6 and t0-x["idle_start"]>=10**9 and t1<x["withdraw"]<x["late"]["start"]
            and x["late"]["end"]<who["expires"]<=who["at"]+15_000_000_000
            and x["late"]["end"]<x["idle_end"] and x["stop"]-x["idle_end"]>=10**9
            and x["stop"]<x["returned"]["start"]<x["returned"]["end"]<d["stop_ns"],"withdrawal or return")
    require(any(t0<=r[4]<r[5]<=t1 for r in d["api"]),"no live inference")
    return dict(site=site,alarm_late=order["late"],alarm_ns=order["alarm_ns"],billing=order["billing"],
                charged=order["training_units"],trial_steps=80,trial_cpu_ns=cpu,span_ns=t1-t0,
                setup_ns=x["held"]["end"]-x["start"],reclaim_ns=x["returned"]["end"]-x["stop"],
                exact=x["late"]["evaluation"]["exact_matches"],
                idle_before=measure(d,x["idle_start"],t0),concurrent=measure(d,t0,t1),
                idle_after=measure(d,x["idle_end"],x["stop"]),release=False)


if __name__=="__main__":
    result = audit(json.loads(Path(sys.argv[1]).read_bytes()),*sys.argv[2:])
    print(json.dumps(result,sort_keys=True))
    require(result["alarm_late"]==0,"alarm deadline exceeded")
