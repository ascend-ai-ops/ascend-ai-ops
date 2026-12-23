"""Recompute both runs and split the recovery interval into observation, decision and serving."""
import json
from engine_path import AT
from engine_review import compare as paths
from engine_recovery_review import compare as restarts
from slot_archive import archived
from slot_review import need

PATH_RUN = ("51371314282","b640b640e1bb7e581a5182320ef0242a9b0dae28",
            "a5c4ebc327619ebc7ad371d08edc1b6b094d0b5ca678a9dd63e6edb617157ed0")
RESTART_RUN = ("51372335812","a71083c7413448c8cc730e8b9c5c53b5954e00d0",
               "4e78d994a120952eada46fa3b096c24df95d6ee3a9ff93cfc602cf8c9a002dbc")


def elapsed(raw):
    result = []
    for block in raw["rows"]:
        for row in block["trials"]:
            if not row["changes"]:
                continue
            _,sent,start,done,changed,_ = row["changes"][1]
            restored = min(call[3] for call in row["calls"] if call[7]==2)
            origin = row["begin"]+AT[1]
            journal = row.get("journal")
            event = journal["events"][1] if journal else {}
            measures = dict(notification=sent-origin,probe_queue=start-sent,probe=done-start,
                            decision=changed-done,first_batch=restored-changed)
            need(min(measures.values())>=0 and sum(measures.values())==restored-origin,
                 "timing breakdown")
            result.append(dict(label=row.get("treatment",row["path"]),sample=raw["sample"],
                               total=restored-origin,mode=event.get("action","direct"),
                               controller=event.get("end",0)-event.get("begin",0),**measures))
    return result


def replay(run,checker):
    _,a,b,report = archived(*run,review=checker)
    events = elapsed(a)+elapsed(b)
    recovery = {}
    for label in sorted({e["label"] for e in events}):
        matches = [e for e in events if e["label"]==label]
        longest = max(matches,key=lambda e:e["total"])
        recovery[label] = dict(count=len(matches),slowest=longest,
                               max_control_ns=max(e["controller"] for e in matches),
                               readbacks=sum(e["mode"]=="read" for e in matches))
    windows = [row for raw in (a,b) for block in raw["rows"] for row in block["trials"]]
    report.update(recovery=recovery,
                  setup_ns=[catalog["setup_ns"] for raw in (a,b) for catalog in raw["catalogs"]],
                  protected=sum(len(row["calls"][::16]) for row in windows),
                  exposure=sum(any(c[2]<row["training"]["end"] and c[3]>row["training"]["start"]
                                   for c in row["calls"]) for row in windows),
                  late_drains=sum(c[0]<x[4]<c[3] for row in windows for x in row["changes"]
                                  for c in row["calls"]))
    return report


if __name__=="__main__":
    print(json.dumps(dict(engine=replay(PATH_RUN,paths),restart=replay(RESTART_RUN,restarts)),indent=2))
