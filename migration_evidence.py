"""Verify retained controls, guarded downloads, paired costs and Ray rollback."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from alarm_review import require
from migration_review import review,MODES,SITES
from order_compat import compare
from outage_review import audit

TRIALS = (
    ("51411099266","d033a09d957b7393a91b039a4cf77abdcf59046d","daf10520e8a32c2b072dea468055d19abee867ed4d051a52813f0adfcc75cfce"),
    ("51412479124","5842f242f47726e394e99bdd3d2cbe7a2c5837f1","b048e1b89f5c06feb1d84cc7018653fe899d0ad8d599bff6ee5b48bc451ee250"))
LIVE = ("51412976185","9133f7a25168e11d67b8eaa142093bdbfea1ab0b","2e29cf98264230424ee68e241f0a0413d4b5f061243eee93d7b6ef3bad18e1df")
STEPS_HASH = "a0def293630356aae387f0e7a3105576e5295ab48b610e4a7a578e8f816a5503"


def read(name,digest):
    raw = Path(__file__).with_name("examples").joinpath(name+".json").read_bytes()
    require(sha256(raw).hexdigest()==digest,"changed evidence "+name)
    return json.loads(raw)


def downloads(summary,records):
    require(set(records)=={"b","c"} and records["b"]["job"]!=records["c"]["job"],"candidate jobs")
    for site,record in records.items():
        require(type(record["job"]) is int and record["job"]>0 and
                record["steps"]==["success" if m in summary["resumed"][site] else "skipped" for m in MODES],
                "artifact availability")


def study():
    jobs = read("migration-downloads",STEPS_HASH)
    results = {}
    for run,sha,digest in TRIALS:
        reports = read("migration-"+run,digest)
        info = review(reports,sha,run+"-1")
        downloads(info,jobs[run])
        costs = {}
        for site in SITES:
            modes = reports[site]["trials"]
            cpu = {m:median(t["elapsed"][-1][1] for t in modes[m]) for m in MODES}
            costs[site] = {m:round(ns/cpu["native"],3) for m,ns in cpu.items()}
        info["cpu_ratios"] = costs
        results[run] = info
    run,sha,digest = LIVE
    pair = read("state-"+run,digest)
    current = audit(pair["order"],sha,run+"-1",stalled=True)
    require(current["all_within_budget"] and current["billing"][-1]=="matched","incomplete order")
    return dict(experiments=results,alarm_ns=current["alarm_ns"],requests=current["batches"]*4,
                direct_step=current["verified_direct_step"],rollback_step=current["rollback_step"],
                local_updates=current["training_units"],billing=current["billing"],
                screening=compare(pair["order"],pair["cpu"]),release=False)


if __name__=="__main__":
    print(json.dumps(study(),sort_keys=True,indent=2))
