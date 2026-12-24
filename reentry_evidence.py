"""Retain the full returning-order timeline. Keep release independent of lab stop time."""
import json
from pathlib import Path

from alarm_review import require
from cut_review import fingerprint
from reentry_review import audit

REV = "14b2dbf54b0b4dcb76c8fa2749121289516687d0"
RUN = "51479158613"
PIN = "7801811dbd690356786104f7ab0df385119740f96d2fc74bacc1875bb8ab812b"


def load():
    folder = Path(__file__).with_name("examples")
    return {"order-"+g:json.loads((folder/f"reentry-{RUN}-{g}.json").read_bytes()) for g in "AB"}


def replay(d):
    require(fingerprint(d)==PIN and set(d)=={"order-A","order-B"},"archive changed")
    require(len({v["reentry"]["host"] for v in d.values()})==2,"same host")
    reports = {k[-1]:audit(order,REV,RUN+"-1",k[-1]) for k,order in d.items()}
    for k,v in d.items():
        for r in v["reentry"]["rounds"]:
            c = r["customer"]
            stats = reports[k[-1]]["methods"][r["method"]]
            stats["verify_ns"] = c["end"]-c["warm"]
            stats["reply_ns"] = r["receipt"]-c["end"]
            terms = ("request_ns","stop_wait_ns","retire_ns","handoff_ns","warm_ns","verify_ns","reply_ns")
            require(sum(stats[t] for t in terms)==stats["completion_ns"],"missing time")
    return reports


def compare(reports):
    change = {}
    for k,report in reports.items():
        a,b = (report["methods"][mode] for mode in ("slice","update"))
        comparable = all(r["arrived_during"] for r in (a,b))
        change[k] = dict(comparable=comparable,
                         stop_saved_ns=a["stop_wait_ns"]-b["stop_wait_ns"],
                         customer_saved_ns=a["completion_ns"]-b["completion_ns"],
                         extra_work_saved=a["after_stop"]-b["after_stop"],
                         p95_change_ns=b["service"]["p95_ns"]-a["service"]["p95_ns"])
    return dict(sites=change,release=False)


if __name__=="__main__":
    reports = replay(load())
    print(json.dumps(dict(reports=reports,comparison=compare(reports)),sort_keys=True))
