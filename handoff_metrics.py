"""Reconstruct per-policy delivery, outstanding and billing from the two sealed ledgers."""
from collections import Counter
import json
import sys
from delivery_pressure import ARMS,SITES,pressure_schedule
from pathlib import Path

from delivery_protocol import MODES,schedule
from slot_protocol import MS
from slot_review import need

FIELDS = ("offered","timely","priority_missed","source","recovered","billed","discarded","standby","late_training")


CONFIRMED_FIELDS = FIELDS+("diverted","posted_timely","confirmed")


def metrics(source,target,review):
    extended = "manifests" in source
    rows = list((pressure_schedule if extended else schedule)(source["seed"]))
    def label(case):
        return case["site"]+"/"+case["mode"] if extended else case["mode"]
    modes = [s+"/"+m for s in SITES for m in ARMS] if extended else MODES
    fields = CONFIRMED_FIELDS if extended else FIELDS
    groups = {m:Counter({k:0 for k in fields}) for m in modes}
    for gen,(case,row) in enumerate(zip(rows,source["records"]),1):
        out = groups[label(case)]
        out["late_training"] += int(row["training"]["start"]-row["begin"]-case["train"]>75*MS)
        for event in row["events"]:
            out["offered"] += 1
            if event["state"]=="discard":
                out["discarded"] += 1
            accepted = event["state"]=="accept"
            i = event["index"]
            if extended:
                out["diverted"] += int(event.get("lane")=="priority")
                if accepted:
                    out["confirmed"] += int(event["finished"]<=event["accounted"]<=event["released"])
                    out["posted_timely"] += int(event["accounted"]-row["begin"]-10*i*MS<=25*MS)
            if accepted:
                elapsed = event["finished"]-row["begin"]-10*i*MS
                out["timely"] += int(elapsed<=25*MS)
                out["standby"] += int(event["epoch"]==3)
            out["priority_missed"] += int(i%16==0 and (not accepted or elapsed>100*MS))
    for name,host in (("source",source),("recovered",target)):
        for key,_,_ in host["accepted"]:
            gen = int(key.split("/")[0])
            item = groups[label(rows[gen-1])]
            item[name] += 1
            item["billed"] += 1
    for mode,row in groups.items():
        if extended:
            site,arm = mode.split("/")
            stats = review["reviews"][site]["results"][arm]
            need(row["confirmed"]==row["source"] and row["diverted"]==stats["diverted"]
                 and row["posted_timely"]==row["source"]-stats["posted_late"],"confirmation mismatch")
        else:
            stats = review["modes"][mode]
        need(row["offered"]==stats["offered"]==row["billed"] and
             row["source"]==stats["accept"] and row["recovered"]==stats["unserved"] and
             row["timely"]==row["source"]-stats["late"] and row["discarded"]==stats["discard"]
             and row["priority_missed"]==stats["priority_missed"] and
             row["late_training"]==stats["train_late"] and row["standby"]==stats["standby_accepted"],
             "panel and ledger disagree")
    return groups


def snapshot(extended):
    if extended:
        from pressure_archive import capture,TEST
        data = capture(TEST,"confirmed")
    else:
        from handoff_archive import paired
        data = paired()
    return metrics(data[1],data[3],data[4])


if __name__=="__main__":
    counts = snapshot(sys.argv[1:]==["--confirmed"])
    Path("delivery-metrics.json").write_text(json.dumps(counts,sort_keys=True)+"\n")
    print(json.dumps(counts,indent=2))
