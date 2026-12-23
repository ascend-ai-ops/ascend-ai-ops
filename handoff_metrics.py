"""Reconstruct per-policy delivery, outstanding and billing from the two sealed ledgers."""
from collections import Counter
import json
from pathlib import Path

from delivery_protocol import MODES,schedule
from slot_protocol import MS
from slot_review import need

FIELDS = ("offered","timely","priority_missed","source","recovered","billed","discarded","standby","late_training")


def metrics(source,target,review):
    groups = {m:Counter({k:0 for k in FIELDS}) for m in MODES}
    rows = list(schedule(source["seed"]))
    for gen,(case,row) in enumerate(zip(rows,source["records"]),1):
        out = groups[case["mode"]]
        out["late_training"] += int(row["training"]["start"]-row["begin"]-case["train"]>75*MS)
        for event in row["events"]:
            out["offered"] += 1
            if event["state"]=="discard":
                out["discarded"] += 1
            accepted = event["state"]=="accept"
            i = event["index"]
            if accepted:
                elapsed = event["finished"]-row["begin"]-10*i*MS
                out["timely"] += int(elapsed<=25*MS)
                out["standby"] += int(event["epoch"]==3)
            out["priority_missed"] += int(i%16==0 and (not accepted or elapsed>100*MS))
    for name,host in (("source",source),("recovered",target)):
        for key,_,_ in host["accepted"]:
            gen = int(key.split("/")[0])
            item = groups[rows[gen-1]["mode"]]
            item[name] += 1
            item["billed"] += 1
    for mode,row in groups.items():
        stats = review["modes"][mode]
        need(row["offered"]==stats["offered"]==row["billed"] and
             row["source"]==stats["accept"] and row["recovered"]==stats["unserved"] and
             row["timely"]==row["source"]-stats["late"] and row["discarded"]==stats["discard"]
             and row["priority_missed"]==stats["priority_missed"] and
             row["late_training"]==stats["train_late"] and row["standby"]==stats["standby_accepted"],
             "panel and ledger disagree")
    return groups


if __name__=="__main__":
    from handoff_archive import paired
    _,a,_,b,report = paired()
    snapshot = metrics(a,b,report)
    Path("delivery-metrics.json").write_text(json.dumps(snapshot,sort_keys=True)+"\n")
    print(json.dumps(snapshot,indent=2))
