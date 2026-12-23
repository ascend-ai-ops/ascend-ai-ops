"""Offline audit of two independent traffic draws, their controls and interrupted accounting."""
from hashlib import sha256
import json
from pathlib import Path

from pressure_archive import capture
import proof_holdout as hold
from proof_monitor import snapshot,verify
import proof_pipeline as dev
from proof_score import score,decide
from slot_review import need

HELD = ("51397997722","0fb3732ef4a89fd9758bbb73115506195b5b1064",
        "c53bfe768d5acc74f89d993026900567d38a8773f22a69c6f773bb2fed18a949")
OBS = ("51398330970","eca11fbaa064f2b97b1a5009062dc554ee8f1afa",
       "3248d27af91a66ce1899795c6c96ce719f33980942e8c58ba71898f09d87eb53")


def dashboard():
    run,commit,digest = OBS
    raw = Path(__file__).with_name("examples").joinpath("proof-watch-"+run+".json").read_bytes()
    need(sha256(raw).hexdigest()==digest,"changed observation")
    data = json.loads(raw)
    expected = snapshot(data["proof-crash"],commit,run)
    need(expected==data["proof-metrics"],"wrong inputs")
    sizes = verify(data["proof-trace"],expected)
    return dict(panels=sizes,interruptions=data["proof-crash"]["summary"],
                alerts={frame["name"]:frame["alerts"] for frame in data["proof-trace"]})


def coverage(cases,source):
    """Keep all runs in the main result. Also show strata that received the intended hold."""
    missed = []
    for i,(c,row) in enumerate(zip(cases,source["records"]),1):
        x = row["events"][c["proof_at"]]
        if c["proof_ms"] and "accounted" not in x:
            missed.append(dict(window=i,mode=c["mode"],stratum=c["stratum"],state=x["state"]))
    exclude = {entry["stratum"] for entry in missed}
    check = {}
    for c,row in zip(cases,source["records"]):
        if c["stratum"] in exclude:
            continue
        costs = check.setdefault(c["mode"],dict(windows=0,service=0,confirmed=0))
        costs["windows"] += 1
        for e in row["events"]:
            if e["state"]=="accept":
                i = e["index"]
                cutoff = row["begin"]+c["arrivals"][i]+(100 if i in c["priority"] else 25)*dev.MS
                costs["service"] += int(e["finished"]<=cutoff)
                costs["confirmed"] += int(e["accounted"]<=cutoff and
                                          (e["limit"] is None or e["accounted"]<e["limit"]))
    need(len(check)==4 and all(row["windows"]==2*(18-len(exclude)) for row in check.values()),
         "unmatched subset")
    return dict(missing=missed,matched=check,diagnostic_only=True)


def describe(plan,a,report):
    cases = list(plan.schedule(a["seed"]))
    rewards = score(cases,a,report)
    by_mode = {}
    for name,counts in report["modes"].items():
        peaks = []
        for case,row in zip(cases,a["records"]):
            if case["mode"]!=name:
                continue
            jobs = [e for e in row["events"] if e["state"]=="accept"]
            peaks.append(max(sum(p["finished"]<=q["finished"]<p["accounted"] for p in jobs) for q in jobs))
        need(len(peaks)==36 and sum(peaks)==counts["peak_sum"],"incorrect confirmation backlog")
        by_mode[name] = dict(max_outstanding=max(peaks),**{k:counts[k] for k in
            ("priority_missed","ordinary_missed","priority_without_timely_proof","ordinary_without_timely_proof",
             "posting_crossed","over_cap_windows","pruned","saved_files","train_late","proof_hold","unserved")})
    ms = [c["proof_ms"] for c in cases if c["proof_ms"]]
    return dict(coverage=coverage(cases,a),rewards=rewards,observations=by_mode,local_review=report["reviews"],
                wait_range_ms=[min(ms),max(ms)],injected_beyond_reserve=sum(t*dev.MS>dev.RESERVE for t in ms),
                windows=report["totals"]["windows"],updates=report["totals"]["updates"],
                overlapping=report["totals"]["overlap"],orders=report["billable"],
                recovered=report["recovered"],retries=report["retries"],original_25ms_misses=report["original_misses"])


def study():
    _,a,_,b,development = capture(hold.DEVELOPMENT,"pipeline")
    fixed,h,_,j,held = capture(HELD,"holdout")
    need(a["seed"]!=h["seed"] and h["quota"]==a["quota"] and b["quota"]==j["quota"]
         and a["runtime"]==h["runtime"] and b["runtime"]==j["runtime"]
         and fixed["reserve_ns"]==hold.derive(a)==dev.RESERVE and fixed["holdout"]==hold.DEVELOPMENT[0],
         "changed holdout envelope")
    first = describe(dev,a,development)
    second = describe(hold,h,held)
    need(second["injected_beyond_reserve"]>0,"missing extrapolation")
    return dict(development=first,holdout=second,governance=decide(second["rewards"],held),
                monitoring=dashboard(),release=False)


if __name__=="__main__":
    print(json.dumps(study(),sort_keys=True,indent=2))
