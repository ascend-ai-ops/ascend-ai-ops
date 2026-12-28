"""Replay frozen order artifacts and compare arrival-to-receipt with monitor-only time."""
from hashlib import sha256
import json
from pathlib import Path

from alarm_review import require
from inflight_review import audit
from pool_review import LIMIT

FIRST = ("51427520555","d2083ff99f74a59778ac77262801e321d53cd657",
         "ea5ad9a7414193b40fdd5abaa338d12ed2404a6bd559cf530d1767f7c27bf416")


def load(trial,mode=None):
    number,commit,digest = trial
    suffix = "-"+mode if mode else ""
    raw = Path(__file__).with_name("examples").joinpath("jointstop-"+number+suffix+".json").read_bytes()
    require(sha256(raw).hexdigest()==digest,"retained order changed")
    data = json.loads(raw)
    return data,audit(data,commit,number+"-1",mode)


def check_pair(trials):
    orders = {}
    reports = {}
    for mode in ("inline","parallel"):
        orders[mode],reports[mode] = load(trials[mode],mode)
    a,b = orders["inline"],orders["parallel"]
    require(a["state_audit"]["machine"]["boot"]!=b["state_audit"]["machine"]["boot"],"same host")
    require(a["commit"]==b["commit"] and a["order"]["contract"]==b["order"]["contract"]
            and a["order"]["run"]==b["order"]["run"],"not paired")
    for mode,report in reports.items():
        require(report["late"]==(2 if mode=="inline" else 0) and
                report["alarm_budget_met"]==(mode=="parallel") and
                max(report["monitor_only_ns"])<=250_000_000,"unexpected release gate")
    return reports


def pair(number,inline,parallel):
    commit = "67ccc521968f3117f7f52a3836eab148f6f05449"
    return {"inline":(number,commit,inline),"parallel":(number,commit,parallel)}


PAIR = pair("51429404930",
            "66c597bb02993a990817ec74c981c4de2dbf9e354128476727d210090390f861",
            "8817d25b54bb276b3c0dfa8f557e5998605af62dcd1227643a4335c4fd4d4d11")


REPEAT = pair("51429919153",
              "b48bbc03659bedb06d0f8c2aaea2f18e219e3a5358fcac9086fb5d6d42a0c45d",
              "1e03149249e6627c1998330a487a8a9a4b8931efe5fb6c56f80529b59ebb7cf3")


def split_time(data,report,index=1):
    check = data["primary_checks"][index]
    phase = check["phase"]
    start = data["inflight"]["arrival"] if phase == "other_free" else check["due"]
    # Expired and revoked probes have no corresponding alarm in the delivered stream.
    claim, = [p["checked"] for p in data["probes"] if p["phase"] == phase]
    alarm = data["alarms"][index]
    require(alarm[0] == phase, "unrelated alarm clock")
    model,received = alarm[4:6]
    intervals = dict(queue=check["due"]-start,monitor=check["at"]-check["due"],
                     grant=claim-check["at"],execution=model-claim,receipt=received-model)
    require(min(intervals.values())>=0 and sum(intervals.values())==report["alarm_ns"][index],
            "unaccounted time")
    return dict(stages_ns=intervals,margin_ns=LIMIT-(received-start))


def study():
    _,first = load(FIRST)
    require(first["late"]==0 and not first["release"],"first run")
    pairs = []
    for trial in (PAIR,REPEAT):
        reports = check_pair(trial)
        for mode,report in reports.items():
            data,_ = load(trial[mode],mode)
            report.update(split_time(data,report))
        pairs.append(dict(run=trial["inline"][0],methods=reports))
    return dict(first=first,pairs=pairs,release=False)


if __name__=="__main__":
    print(json.dumps(study(),sort_keys=True,indent=2))
