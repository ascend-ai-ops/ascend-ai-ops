"""Validate observed capacity, the actual business sequence and pinned compiler outputs."""
from hashlib import sha256
import json

from alarm_review import require, same

COMPILER = "002386cf9c44212c49fe25c620d49a63c9e33513d1544739e7d00f39fc82f283"
# Frozen CPU fixture in ascend-serving at fa951f87. Full objects, routes and auto_apply included.
DEPLOY = "081c62a02749f2dc0893ec1df6f945e7e959d51a32f2fb346e5ceffb2c1410f2"
ADOPT = "bcd518c76fc86d015860f391d583411996f5677eabca498c4a828970e6caa702"
INITIAL = "89a222d5665e9db402b7150c7973b10d2df7eacbdcc9c6089cbdaf598042b247"


def identity(plan):
    if isinstance(plan,str):
        require(plan in ("hold","capacity"),"unknown decision")
        return plan
    require(plan["auto_apply"] is False,"unexpected application")
    return sha256(json.dumps(plan,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def audit(data):
    current = data.get("planning")
    require(current and current["compiler"]==COMPILER and current["apply"] is False,"unknown compiler")
    events = data["order"]["events"]
    rows = current["track"]
    require(len(rows)==10,"deployment count")
    states = [r["at"] for r in data["states"]]
    readings = current["readings"]
    a,b = readings
    for i,point in enumerate(readings):
        require(type(point["at"])==int and point["failed"]==data["readings"][-1]["failed"]
                and point["up"]==[1] and point["training"]==[1] and point["online"]==[0]
                and point["free"]==[2,1,0] and point["epoch"]==[5+i],"unconfirmed availability")
    require(0<b["at"]-a["at"]<=2_000_000_000,"unstable pool")
    sequence = [e["name"] for e in events]+["released","frame-5","frame-6"]
    end_times = [states[1],events[2]["at"],states[2],events[4]["at"],events[5]["at"],
                 states[3],data["alarms"][3][2],a["at"],b["at"],data["stop_ns"]]
    start_times = [e["at"] for e in events]+[states[4],a["at"],b["at"]]
    known = ["capacity","hold","hold","hold","hold",DEPLOY,"capacity",DEPLOY,DEPLOY,DEPLOY]
    adjusted = ["capacity","hold","hold","hold","hold","capacity","capacity","hold","hold",DEPLOY]
    adopted = [INITIAL]+["hold"]*4+[ADOPT]*5
    for i,row in enumerate(rows):
        snapshot = events[min(i,6)]["snapshot"]
        state = [0,1,1,2,2,2,3,4,4,4][i]
        free = data["states"][state]["free"]
        require(row["name"]==sequence[i] and same(row["policy"],snapshot) and row["free"]==free
                and same(row["returning"],int(3<=i<=5)) and row["steady"] is (i==9),"pool transition")
        require(type(row["start"])==type(row["end"])==int and
                start_times[i]<row["start"]<row["end"]<end_times[i],"decision clock")
        plans = row["plans"]
        require(set(plans)=={"snapshot_only","deploy","adopt"} and
                [identity(plans[k]) for k in ("snapshot_only","deploy","adopt")]
                ==[known[i],adjusted[i],adopted[i]],"different placement")
    require(rows[-1]["end"]-b["at"]<1_000_000_000,"stale capacity")
    require(any(states[4]<r[4]<b["at"] for r in data["api"]),"lacking live inference")
    return dict(snapshot_candidates=known.count(DEPLOY),deployment_candidates=adjusted.count(DEPLOY),
                reuse_candidates=len(adopted)-adopted.count("hold"),returning_training=rows[5]["returning"],
                after_release_ns=rows[-1]["end"]-states[4],applied=0)
