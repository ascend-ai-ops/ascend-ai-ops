"""Reconstruct the outer clock and data-motion gates from retained Actions job records."""
from datetime import datetime, timezone
from restart_review import require


def utc(stamp):
    # Actions reports UTC seconds. Python 3.9 fromisoformat rejects its trailing Z.
    require(type(stamp)==str and len(stamp)==20 and stamp.endswith("Z"),"UTC timestamp")
    return datetime.strptime(stamp,"%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def interval(row):
    return (utc(row["started_at"]),utc(row["completed_at"]))


def audit(record,commit,run,candidates,*,exhausted=False):
    require(len(candidates)==3 if exhausted else 1<=len(candidates)<=3,"site count")
    require(record["commit"]==commit and record["run"]==run and record["conclusion"]=="success",
            "different workflow")
    jobs = record["jobs"]
    expected = ["receipts","actors"]+[f"site{i+1} / candidate" for i in range(len(candidates))]
    require([r["name"] for r in jobs]==expected+["independent-review"] and
            all(j["conclusion"]=="success" for j in jobs),"site sequence")
    created = utc(record["created"])
    previous = created
    sites = []
    for j in jobs:
        start,end = interval(j)
        require(previous<=start<end,"job order")
        if j["name"].startswith("site"):
            slot = len(sites)+1
            candidate = candidates[slot-1]
            require(slot==candidate["slot"] and candidate["eligible"] is (not exhausted and slot==len(candidates)),
                    "eligibility")
            spans = {}
            last = start
            for step in j["steps"]:
                n = step["number"]
                if n not in (4,5,6,7,8,9,10):
                    continue
                prefix = {4:"docker build",5:"actions/download-artifact",6:"recovery_site.py select",
                          7:"actions/upload-artifact",8:"actions/download-artifact",
                          9:"Change volumes",10:"actions/upload-artifact"}[n]
                require(n not in spans and prefix in step["name"],"ambiguous job stage")
                t0,t1 = interval(step)
                require(last<=t0<=t1<=end,"step clock")
                last = t1
                active = n<=7 or candidate["eligible"]
                require(step["conclusion"]==("success" if active else "skipped"),"transfer mismatch")
                spans[n] = int((t1-t0).total_seconds()) if active else 0
            require(len(spans)==7,"missing steps")
            sites.append(dict(job=j["id"],wait_s=int((start-previous).total_seconds()),
                              wall_s=int((end-start).total_seconds()),build_s=spans[4],
                              select_s=spans[6],download_s=spans[8],recovery_s=spans[9],
                              downloaded=candidate["eligible"]))
        previous = end
    return dict(elapsed_s=int((previous-created).total_seconds()),sites=sites,release=False)
