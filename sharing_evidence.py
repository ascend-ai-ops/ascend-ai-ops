"""Recompute each timing, host veto, and dashboard gauge from the pinned sharing experiment."""
import json
from pathlib import Path
from statistics import median

from alarm_review import require,same
from cpu_sharing import MODES
from cpu_sharing_review import compare
from cut_review import fingerprint
from quota_cadence_review import vote

ROOT = Path(__file__).with_name("examples")
RUN = "51455334936"
PIN = "2b46ae52ce73d826ad674eae061f31e4c25cc47f1ca17465e4f426d3cd5ebba2"


def load():
    def read(label):
        return json.loads((ROOT/f"sharing-{RUN}-{label}.json").read_bytes())
    d = read("review")
    for g in "AB":
        d["samples"][g]["trials"] = [read(g+n) for n in "12345678"]
    return d


def replay(data):
    require(data["key"]==RUN+"-1" and data["rev"]=="ee22e344d278f59cd098ff3a99613413891f9c57"
            and fingerprint(data)==PIN,"different placement experiment")
    r = compare(data["samples"],data["rev"],data["key"])
    require(same(r,data["decision"]),"decision changed")
    return r


def table(report):
    rows = {}
    for g,pairs in report["pairs"].items():
        for mode in MODES:
            comparisons = [(a,b) for d in pairs.values() for a,b in zip(d["free"],d[mode])]
            series = [b for a,b in comparisons]
            require(len(series)==8,"not paired")
            rows[g+"/"+mode] = dict(timely=sum(w["timely"] for w in series),
                protected=sum(len(w["protected"]) for w in series),full=sum(w["timely"]==180 for w in series),
                clear=sum(not vote(a,b) for a,b in comparisons),
                wait_ns=int(median(w["infer"]["wait_ns"] for w in series)),
                learner_wait_ns=int(median(w["learn"]["wait_ns"] for w in series)),
                throttled=sum(w["nr_throttled"]>0 for w in series),steps=sum(w["steps"] for w in series),
                span_ns=int(median(w["duration_ns"] for w in series)),
                cpu_ns=int(median(w["cpu_ns"] for w in series)))
    return rows


if __name__=="__main__":
    result = replay(load())
    print(json.dumps(table(result),sort_keys=True))
    print(json.dumps(result["summary"],sort_keys=True))
