"""Replay raw Prometheus rows, dashboard responses, admission and reader handoffs."""
import json
from pathlib import Path
import sys

from alarm_review import require,same
from cut_review import fingerprint
from sharing_evidence import load,replay,table
from sharing_gate import CASES,Gate,MAX_MS,PREFIX,decode,readings

FIELDS = ("timely","protected","steps","wait_ns","throttled","clear")
REASONS = {"missing":"incomplete","down":"down","stale":"stale","duplicate":"duplicate",
           "changed":"insufficient_stability","revoked":"health_or_permission",
           "manual":"manual","close":"health_or_permission"}


def audit(data,rev,key):
    require(data["key"]==key and data["rev"]==rev and data["release"] is False
            and len(data["events"])==len(CASES)
            and data["exprs"]==[PREFIX+k+'{job="sharing"}' for k in FIELDS],"wrong monitoring run")
    expected = table(replay(load()))
    digest = fingerprint(expected)
    gate = Gate(expected)
    active = None
    pids = set()
    previous = 0
    for index,(case,event) in enumerate(zip(CASES,data["events"])):
        now = event["now"]
        require(event["case"]==case and type(now)==int and now>previous,"timeline")
        previous = now
        d = decode(event["rows"])
        if case=="down":
            require(same(d,dict(up=0,values={})),"stale results during outage")
        else:
            sent = d["stamp"]+60000*int(case=="stale")
            require(0<=now-sent<=MAX_MS and same(d,dict(up=1,**readings(case,index,sent,expected))),
                    "unknown or stale scrape")
        gauges = [sorted(v[k] for v in d["values"].values() if k in v) for k in FIELDS]
        require(event["gauges"]==gauges,"panel mismatch")
        decision = gate.observe(d,now)
        change = event["receipt"]
        action = "open" if case=="confirm" else ("drain" if case in REASONS else "hold")
        require(same(decision,event["decision"]) and decision["reason"]==REASONS.get(case,"eligible")
                and decision["action"]==action and not decision["release"],"incorrect reader action")
        if action=="open":
            pid = change["pid"]
            require(active is None and type(pid)==int and pid>0 and pid not in pids and
                    same(change,dict(pid=pid,epoch=len(pids)+1,table=digest)),"wrong reader")
            active = change
            pids.add(pid)
        elif action=="drain":
            require(active is not None and same(change,dict(active,response="drained")),"unconfirmed exit")
            active = None
        else:
            require(active is None and change is None,"read before recovery")
    require(active is None and len(pids)==8,"missing handoffs")
    return dict(scrapes=len(CASES),panels=len(FIELDS),opened=len(pids),drained=len(pids),release=False)


if __name__=="__main__":
    print(json.dumps(audit(json.loads(Path("watch.json").read_bytes()),*sys.argv[1:])))
