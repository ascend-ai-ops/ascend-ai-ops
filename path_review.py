"""Independent oracle for a fixed, single-exporter operator path drill."""
import json
from pathlib import Path
import sys

CASES = ("initial","stable","port_down","controller_rebuild","volume_full","inode_limit",
         "stale_metadata","missing_mount","offline","recovering","stable_again")
FLOOR = {"compute":("slot",1),"port":("Mbit/s",800),"backup":("Mbit/s",800),
         "controller":("IOPS",300),"volume":("MiB",800),"mount":("inode",4),
         "metadata":("ops/s",25)}


def expected(i):
    if i == 8:
        return {("up",None,None):0}
    rows = {("up",None,None):1,("ascend_ops_path_frame",None,None):i}
    for key,(unit,reserve) in FLOOR.items():
        free = reserve*(3 if key=="backup" else 4)
        if {3:"controller",4:"volume",5:"mount"}.get(i) == key:
            free = reserve
        if not (i==7 and key=="mount"):
            rows["ascend_ops_path_free",key,unit] = free
        rows["ascend_ops_path_age_s",key,"s"] = 16 if i==6 and key=="metadata" else 2
        rows["ascend_ops_path_healthy",key,"bool"] = int(i!=2 or key!="port")
    return rows


def review(data, commit):
    events = data["events"]
    if (data["commit"] != commit or data["release"] is not False
            or [e["case"] for e in events] != list(CASES)):
        raise ValueError("wrong run or case order")
    last = 0
    for i, event in enumerate(events):
        metrics = {}
        stamps = set()
        for row in event["rows"]:
            tags = dict(row["metric"])
            name = tags.pop("__name__"),tags.pop("resource",None),tags.pop("unit",None)
            if name in metrics or tags != {"job":"ascend-ops-path","instance":"127.0.0.1:8101"}:
                raise ValueError("wrong source or ambiguous series")
            stamps.add(row["value"][0])
            metrics[name] = float(row["value"][1])
        counts = [1,0,0,0] if i==8 else [1,7,7,6 if i==7 else 7]
        if len(stamps)!=1 or metrics != expected(i) or event["series"] != counts:
            raise ValueError("incorrect panel or resource measurements")
        t = event["time_ns"]
        if type(t) is not int or t <= last or (i in (1,10) and t-last > 5_000_000_000):
            raise ValueError("observation cadence")
        last = t
        mode = "hold" if 3<=i<=8 else "lab-candidate" if i in (1,10) else "schedule"
        route = None if mode=="hold" else "west" if i==2 else "east"
        capacity = {None:None,"west":2,"east":3}[route]
        d = event["decision"]
        if (d["apply"] is not False or (d["mode"],d.get("path"),d.get("streams")) != (mode,route,capacity)):
            raise ValueError("route, capacity or permission")
    return dict(events=len(events), held=6, schedule=3, lab_candidates=2, release=False)


if __name__ == "__main__":
    print(review(json.loads(Path(sys.argv[1]).read_bytes()), sys.argv[2]))
