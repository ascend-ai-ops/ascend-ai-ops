"""Verify retained evening orders and expose full alarm latency and non-billable attempts."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from alarm_review import require
from outage_review import audit

TRIALS = {
    "sidecars": ("51406401589","9d8de83c87122017ece4ead6d0baf69cea7fe8ee",
                 "f49dc6d28e8b1724735b054b380220123cca585b1d6ad93accb38904625958c5"),
    "burst": ("51407173711","e13eb2a0349d0d9e658e010da506461e7197e067",
              "3e673cbb65a8d64e04d4725fee7c862fce19ea0e4d5f6df4161a2c517a1eac90"),
}


def load(name):
    run,_,digest = TRIALS[name]
    raw = Path(__file__).with_name("examples").joinpath("order-"+run+".json").read_bytes()
    require(sha256(raw).hexdigest()==digest,"changed order archive")
    return json.loads(raw)


def summarize(name,record):
    run,revision,_ = TRIALS[name]
    r = audit(record,revision,run+"-1",stalled=name=="burst")
    require(r["billing"]==["pending","pending","matched","matched"] and r["training_units"]==4,
            "unsettled training")
    old,new = record["owners"][2:]
    ledger = {}
    counted = {}
    for row in record["order"]["meter"]:
        line = row["line"]
        event = line["event"]
        if event in ledger:
            require(row==ledger[event],"reused event")
            continue
        ledger[event] = row
        owner = line["owner"]
        counted[owner] = counted.get(owner,0)+line["units"]
    require(counted=={old:2,new:2},"unbalanced owner totals")
    intervals = r["alarm_ns"]
    require(intervals==[alarm[5]-primary["due"] for alarm,primary in
                       zip(record["alarms"],record["primary_checks"])],"incomplete budget")
    return dict(run=run,requests=4*r["batches"],api_p95_ns=r["api_p95_ns"],
                alarms=r["alarms"],late=r["late"],including_monitor_ns=intervals,
                dispatch_only_ns=r["dispatch_only_ns"],primary_wait_ns=r["primary_wait_ns"],
                within_budget=r["alarm_budget_met"],inference_batches_during_fault=r["concurrent_batches"],
                denied=r["denied"],duplicates_refused=r["rejected_replays"],committed=r["training_units"],
                old_units=counted[old],new_units=counted[new],meter_events=len(ledger),
                matched=r["billing"][-1],applied=r["applied"],release=False)


def study():
    trials = {k:load(k) for k in TRIALS}
    results = {k:summarize(k,v) for k,v in trials.items()}
    require(all(r["within_budget"] and r["late"]==0 for r in results.values()),"deadline missed")
    first,second = [v["reference"] for v in trials.values()]
    mismatch = dict(identical=first==second,model=first["digest"]==second["digest"],
                    reward_gap=abs(first["expected_reward"]-second["expected_reward"]),
                    transfer_allowed=False)
    require(not mismatch["model"] and mismatch["reward_gap"]>0 and
            first["exact_matches"]==second["exact_matches"]==32,"lost cross-run counterexample")
    delayed = deepcopy(trials["sidecars"])
    delayed["alarms"][1][5] += 180_000_000
    changed = summarize("sidecars",delayed)
    short,full = changed["dispatch_only_ns"][1],changed["including_monitor_ns"][1]
    require(short<=250_000_000<full and changed["late"]==2 and not changed["within_budget"],
            "false acceptance when telemetry wait omitted")
    return dict(trials=results,cross_run=mismatch,synthetic_delay=dict(dispatch_ns=short,complete_ns=full,
                late=changed["late"]),release=False)


if __name__=="__main__":
    print(json.dumps(study(),indent=2,sort_keys=True))
