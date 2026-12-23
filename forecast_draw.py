"""Upload read-only capacity predictions before generating either later traffic seed."""
import json
import os
from pathlib import Path
import secrets
import sys
import time

from alarm_review import require
from cut_review import boot,fingerprint
from forecast_review import CONTRACT,MS,RAY,allocation,check_forecast,features
from learning_draw import layout
from proposal_replay import order
from quota_cadence_draw import execute


def topology():
    # Only expose model name and aggregate virtual topology, never runner identifiers.
    cores = set()
    mask = os.sched_getaffinity(0)
    for cpu in mask:
        path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        cores.add(tuple((path/k).read_text().strip() for k in ("physical_package_id","core_id")))
    model = next(s.split(":",1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                 if s.startswith("model name"))
    return dict(threads=len(mask),cores=len(cores),model=model)


def draw(rev,key,label,modes):
    seed = secrets.randbits(52)
    data = dict(seed=seed,sampled_ns=time.monotonic_ns(),host=boot(),topology=topology(),
                key=key,ray=RAY,label=label,rev=rev,trials=[])
    for i,mode in enumerate(modes):
        data["trials"].append(execute(i,10000,seed,"learning_trial.py",("-e","MODE="+mode)))
    return data


def predict(d,decision,api,*,clock=None):
    contract = api.Contract(**CONTRACT)
    rows = features(d,decision)
    issued = (clock or time.monotonic_ns)()
    arms = {}
    for arm,x in rows.items():
        host = dict(allocation(d),arm=arm)
        b = x["mixed"]
        sample = dict(scope=api.scope(contract,host),observed_ms=x["observed_ms"],steps=b["steps"],
                      batches=180,timely=b["timely"],p95_ns=b["p95_ns"])
        arms[arm] = dict(solo=x["steps"]>=contract.minimum_steps,sample=sample,
                         joint=api.forecast(contract,host,sample,issued//MS))
    return dict(early=d,forecast=dict(source=fingerprint(d),contract=CONTRACT,issued_ns=issued,
                                     arms=arms,release=False))


if __name__=="__main__":
    label,rev = os.environ["DRAW"],os.environ["GITHUB_SHA"]
    key = os.environ["GITHUB_RUN_ID"]+"-"+os.environ["GITHUB_RUN_ATTEMPT"]
    require(os.environ["RAY_REV"]==RAY,"unexpected Ray revision")
    source = Path("before-"+label+".json")
    if sys.argv[1:]==["before"]:
        sys.path.insert(0,"ray-source")
        from ray_ascend import workload_fit
        ticket = predict(draw(rev,key,label,layout(label)[:2]),order(),workload_fit)
        check_forecast(ticket,order(),rev,key,label)
        source.write_text(json.dumps(ticket,separators=(",",":")))
        with open(os.environ["GITHUB_OUTPUT"],"a") as out:
            print("pin="+fingerprint(ticket),file=out)
    elif sys.argv[1:]==["future"]:
        ticket = json.loads(source.read_bytes())
        require(os.environ["PIN"]==fingerprint(ticket),"changed precommit")
        check_forecast(ticket,order(),rev,key,label)
        future = dict(sealed=fingerprint(ticket),draws=[draw(rev,key,label,["free"]) for _ in range(2)])
        Path("future-"+label+".json").write_text(json.dumps(future,separators=(",",":")))
    else:
        raise ValueError("unknown phase")
