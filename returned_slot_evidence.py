"""Verify customer continuity and a separate disposable training budget on two runners."""
import json
from pathlib import Path

from alarm_review import require
from cut_review import fingerprint
from returned_slot_review import audit

REV = "6888c6199f5eaae2bdc6eaf8604ec5a9181561aa"
RUN = "51477833133"
PIN = "7d27503d9411c7f5e501cbdb418f4d3a5d4fe89a92620608b356a8bafb11d8b4"


def load():
    folder = Path(__file__).with_name("examples")
    return {"order-"+g:json.loads((folder/f"returned-slot-{RUN}-{g}.json").read_bytes()) for g in "AB"}


def replay(d):
    require(fingerprint(d)==PIN and set(d)=={"order-A","order-B"},"archive changed")
    require(len({v["slot_trial"]["host"] for v in d.values()})==2,"same host")
    reports = {}
    for k,order in d.items():
        site = k[-1]
        require(order["slot_trial"]["host"]==order["state_audit"]["machine"]["boot"],"host mismatch")
        reports[site] = audit(order,REV,RUN+"-1",site)
    return reports


if __name__=="__main__":
    print(json.dumps(replay(load()),sort_keys=True))
