"""Validate the archived live alarm and CPU pair and locate the first divergent fields."""
from hashlib import sha256
import json
from pathlib import Path
from alarm_review import require
from order_compat import compare
from outage_review import audit

RUN,COMMIT,DIGEST = ("51408484254","2cc1aafc2c6408c7a5960b7e0d615b43cb56b067","c0b23dbd22e7151180a9cccdda0dad006fd38a8e9c4a2248dcf49223d0ee34c8")


def archive():
    raw = Path(__file__).with_name("examples").joinpath("state-"+RUN+".json").read_bytes()
    require(sha256(raw).hexdigest()==DIGEST,"changed calibration or order")
    data = json.loads(raw)
    return data["order"],data["cpu"]


def study():
    data,candidate = archive()
    result = audit(data,COMMIT,RUN+"-1",stalled=True)
    require(result["all_within_budget"] and result["billing"][-1]=="matched","order not settled")
    comparison = compare(data,candidate)
    fields = {}
    for n,(expected,actual) in enumerate(zip(data["state_audit"]["machine"]["baseline"],
                                             candidate["baseline"]),1):
        for key in ("digest","exact_matches","expected_reward"):
            if expected["reference"][key]!=actual["reference"][key]:
                fields.setdefault(key,[]).append(n)
    return dict(calibration=comparison,model_differences=fields,
                alarms=result["alarms"],end_to_end_ns=result["alarm_ns"],
                ordinary_requests=4*result["batches"],matched=result["billing"][-1],
                applied=result["applied"],release=False)


if __name__=="__main__":
    print(json.dumps(study(),indent=2,sort_keys=True))
