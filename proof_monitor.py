"""Verify counts from retained Ray replies and a separate fresh interrupted ledger."""
from collections import Counter
from copy import deepcopy
import json
import os
from pathlib import Path
import sys

from handoff_interruption import sample
from pressure_archive import capture
from proof_crash import verify as verify_crashes
from proof_pipeline import ARMS,schedule
from slot_protocol import MS
from slot_review import need

from proof_holdout import DEVELOPMENT as RUN
FIELDS = ("offered","source","recovered","billed","confirmed","over_cap_windows",
          "priority_missed","ordinary_missed","posting_crossed","priority_without_timely_proof",
          "ordinary_without_timely_proof","pruned","cut_total","cut_confirmed","cut_held",
          "cut_waiting","cut_retry","cut_bill")


def metrics(a,b,report):
    groups = {m:Counter({f:0 for f in FIELDS}) for m in ARMS}
    jobs = list(schedule(a["seed"]))
    for c,r in zip(jobs,a["records"]):
        mode = c["mode"]
        group = groups[mode]
        intervals = []
        for e in r["events"]:
            i = e["index"]
            due = r["begin"]+c["arrivals"][i]
            priority = i in c["priority"]
            cutoff = due+(100 if priority else 25)*MS
            done = e["state"]=="accept"
            group["offered"] += 1
            group["priority_missed" if priority else "ordinary_missed"] += int(not done or e["finished"]>cutoff)
            group["priority_without_timely_proof" if priority else "ordinary_without_timely_proof"] += int(
                not done or e["accounted"]>cutoff)
            if done:
                intervals.extend(((e["finished"],1),(e["accounted"],-1)))
                group["posting_crossed"] += int(e["limit"] is not None and e["accounted"]>=e["limit"])
                group["confirmed"] += 1
            group["pruned"] += int(e.get("pruned",False))
        current = peak = 0
        for _,change in sorted(intervals):
            current += change
            peak = max(peak,current)
        need(current==0,"unfinished proofs")
        group["over_cap_windows"] += int(peak>4)
    for label,source in (("source",a),("recovered",b)):
        for key,_,_ in source["accepted"]:
            n = int(key.split("/")[0])
            group = groups[jobs[n-1]["mode"]]
            group[label] += 1
            group["billed"] += 1
    for mode,group in groups.items():
        stats = report["modes"][mode]
        need(group["source"]==group["confirmed"]==stats["accept"]==stats["proofs"]
             and group["recovered"]==stats["unserved"] and group["offered"]==group["billed"]==stats["offered"]
             and all(group[k]==stats[k] for k in FIELDS[5:12]),"panel and receipt disagree")
    return groups


def snapshot(raw,commit,run):
    need(raw["commit"]==commit and raw["run"]==run and raw["release"] is False,"wrong interruption run")
    summary = verify_crashes(raw["records"],*sample())
    need(summary==raw["summary"],"changed interruption summary")
    _,a,_,b,report = capture(RUN,"pipeline")
    normal = metrics(a,b,report)
    frames = dict(normal=normal)
    for stage in ("before_commit","after_commit"):
        values = deepcopy(normal)
        for m,row in values.items():
            result = summary[m][stage]
            row.update(cut_total=6,cut_confirmed=result["confirmed"],cut_held=result["hold"],
                       cut_waiting=result["not_started"])
        frames[stage] = values
    return frames


def verify(trace,frames):
    stages = ("normal","before_commit","missing","reuse","mismatch","down","after_commit")
    need(len(trace)==len(stages),"incomplete panel trace")
    counts = []
    for name,frame in zip(stages,trace):
        data = frames[name if name in frames else "before_commit"]
        alarms = [["HandoffHeld",m] for m,row in data.items() if row["cut_held"]]
        expected = {str(i):{k:v[field] for k,v in data.items()} for i,field in enumerate(FIELDS,1)}
        if name=="missing":
            alarms.append(["HandoffReceiptMissing",""])
            del expected["17"]["decoupled"]
        if name=="reuse":
            alarms.extend([["HandoffHeldReuse",m] for m in ("capped","pruned")])
            expected["17"]["pruned"] += 1
            expected["18"]["capped"] += 1
        if name=="mismatch":
            alarms.append(["HandoffCutMismatch","serial"])
            expected["13"]["serial"] += 1
        if name=="down":
            alarms = [["HandoffScrapeDown",""]]
            expected = {field:{} for field in expected}
        need(frame["name"]==name and frame["up"]==[int(name!="down")] and frame["alerts"]==sorted(alarms)
             and frame["panels"]==expected,"invalid observation "+name)
        counts.append(sum(len(panel) for panel in expected.values()))
    return counts


if __name__=="__main__":
    path = Path("delivery-metrics.json")
    snapshot_data = snapshot(json.loads(Path("proof-crash.json").read_bytes()),
                             os.environ["GITHUB_SHA"],os.environ["GITHUB_RUN_ID"])
    if sys.argv[1:]==["verify"]:
        need(json.loads(path.read_bytes())==snapshot_data,"unmatched panel source")
        print(verify(json.loads(Path("handoff-trace.json").read_bytes()),snapshot_data))
    else:
        path.write_text(json.dumps(snapshot_data,sort_keys=True)+"\n")
