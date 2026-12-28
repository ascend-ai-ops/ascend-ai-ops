"""Independent scenario oracle, including endpoint consumption, not just client responses."""
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys

from path_review import expected
from restart_review import require, same
from site_review import ARCHIVE

RUN = "51307206293"
REV = "60b0f15fe103bdefc52007a6dddf08696be2c099"
PIN = "cd484334c0bbf85ce6b4fc12e97ad9972754f64ba5c54b13f138bfa14848a259"

SCENES = (
    ("parallel","east","east","dispatch",[200,409],["reserve","arm","served","duplicate"]),
    ("cut","east","west","none",[],["reserve","cancel"]),
    ("west","west","west","dispatch",[200],["reserve","arm","served"]),
    ("loss","west",None,"probe",[403],["reserve","cancel","revoked"]),
    ("still_offline",None,None,"none",[],[]),
    ("recovery","west","west","dispatch",[200],["reserve","arm","served"]),
    ("rejoin","east","east","dispatch",[200],["reserve","arm","served"]),
    ("pressure","east",None,"probe",[403],["reserve","cancel","revoked"]),
    ("late_revoke","east","east","dispatch",[403],["reserve","arm","cancel","revoked"]),
    ("manual",None,None,"none",[],[]),
    ("resume","east","east","dispatch",[200],["reserve","arm","served"]))


def inspect(point,seq,route,groups):
    cutoff = 4<=seq<=12
    offline = 8<=seq<=10
    manual = 19<=seq<=20
    check_frame(point,seq,route,groups,ARCHIVE,cutoff,offline,manual,seq==16)


def check_frame(point,seq,route,groups,obj,cutoff,offline,manual,rebuild=False):
    frame = point["inventory"]
    require(point["seq"]==seq and point["allowed"] is (not manual)
            and 0<point["end"]-point["start"]<5_000_000_000
            and 0<=frame["age_ms"]<=5000,"sampling window")
    client = frame["client"]["ports"]
    require(set(client)==({"west"} if cutoff else {"east","west"}),"cut placement")
    ports = list(client.values())
    require(set(frame["services"])=={"east","west"},"services")
    for side,service in frame["services"].items():
        require(set(service["ports"])=={side} and service["volume"]=="site-"+side
                and service["read_only"] is True,"network or volume")
        ports.extend(service["ports"].values())
        m = service["mount"]
        require(m["matches"] is True and m["readonly"] is True and m["object"]==obj
                and m["available"]>=3200*2**20 and m["inodes"]>=16
                and re.fullmatch("[0-9a-f]{64}",m["group"])
                and groups.setdefault(side,m["group"])==m["group"],"mount")
    for p in ports:
        require(p["up"] is True and type(p["carrier"])==int and p["carrier"]==1
                and p["mtu"]>=1280,"port")
    mon = point["monitor"]
    require(0<mon["issued"]<mon["scraped"]<=mon["at"]<mon["issued"]+5,"scrape clock")
    rows = {}
    for row in mon["rows"]:
        labels = dict(row["metric"])
        key = labels.pop("__name__"),labels.pop("resource",None),labels.pop("unit",None)
        require(key not in rows and labels=={"job":"ascend-ops-path","instance":"127.0.0.1:8101"}
                and math.isclose(row["value"][0],mon["at"],rel_tol=0,abs_tol=.002),"series")
        rows[key] = float(row["value"][1])
    reference = expected(8 if offline else 3 if rebuild else 2 if cutoff else 0)
    if not offline:
        raw = json.dumps([seq,frame],sort_keys=True,separators=(",",":")).encode()
        reference["site_binding",None,None] = int(sha256(raw).hexdigest()[:12],16)
        reference["ascend_ops_path_frame",None,None] = seq
    require(reference==rows,"monitor and discovery diverged")
    reason = "manual" if manual else "telemetry" if offline else "capacity" if rebuild else "read"
    require(same(point["decision"],dict(reason=reason,route=route,experiment=False,
            streams={"east":3,"west":2,None:0}[route])),"planner")


def audit(report,commit,run):
    require(report["commit"]==commit and report["run"]==run and report["archive"]==ARCHIVE
            and report["release"] is False and len(report["frames"])==len(SCENES)
            and set(report["servers"])=={"east","west"},"run")
    expected_grants = {"east":[],"west":[]}
    expected_marks = {"east":[],"west":[]}
    groups = {}
    previous = previous_query = 0
    for i,(frame,scene) in enumerate(zip(report["frames"],SCENES)):
        name,origin,final,kind,statuses,marks = scene
        seq = 2*i+1
        first,last = frame["first"],frame["last"]
        for n,point,route in ((seq,first,origin),(seq+1,last,final)):
            inspect(point,n,route,groups)
            require(point["start"]>previous and point["monitor"]["issued"]>previous_query,"history order")
            previous,previous_query = point["end"],point["monitor"]["at"]
        require(frame["case"]==name and frame["armed"] is ("arm" in marks)
                and frame["kind"]==kind,"handoff")
        require(same(sorted(r["status"] for r in frame["replies"]),statuses),"HTTP")
        for r in frame["replies"]:
            size,obj = (44582,ARCHIVE) if r["status"]==200 else (0,sha256(b"").hexdigest())
            require(r["bytes"]==size and r["object"]==obj and r["elapsed_ns"]>0,"payload")
        if origin:
            limit = first["start"]+10_000_000_000
            if "arm" in marks:
                limit = min(limit,last["start"]+5_000_000_000)
            state = "used" if "served" in marks else "cancelled"
            expected_grants[origin].append([seq,ARCHIVE,limit,state])
            for mark in marks:
                lower = first["end"] if mark=="reserve" else last["end"]
                upper = last["start"] if mark=="reserve" else limit
                expected_marks[origin].append((seq,mark,lower,upper))
    for side,server in report["servers"].items():
        require(same(server["grants"],expected_grants[side])
                and len(server["trace"])==len(expected_marks[side]),"grant history")
        previous = 0
        for row,(seq,mark,lower,upper) in zip(server["trace"],expected_marks[side]):
            require(same(row[:2],[seq,mark]) and lower<row[2]<upper and row[2]>previous,"endpoint order")
            previous = row[2]
    return dict(samples=22,read_receipts=5,denied=3,duplicates=1,
                cancelled=4,filesystem_groups=len(set(groups.values())),release=False)


def verified_window():
    raw = Path(__file__).with_name("examples").joinpath(f"window-{RUN}.json").read_bytes()
    require(sha256(raw).hexdigest()==PIN,"changed test record")
    report = json.loads(raw)
    return report,audit(report,REV,RUN)


if __name__=="__main__":
    print(json.dumps(audit(json.loads(Path("window.json").read_bytes()),*sys.argv[1:])))
