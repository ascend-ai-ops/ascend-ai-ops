"""Recompute both paired studies from the complete command, dispatch and learning records."""
import json
from pathlib import Path
from statistics import median

from alarm_review import require,same
from cut_review import fingerprint
from query_pair import compare as compare_queries
from rollback_cross_review import compare as compare_cross
from rollback_cross import ARMS

ROOT = Path(__file__).with_name("examples")
STUDIES = {
    "query":("51452559582","4bf10873b883f2b7f1dcca487ab8cad98a8193ad",
             "c939edc6dd6173d37df87e4fbbb323d14436ca95e030c29c4e8a8b4e08af5e61",compare_queries),
    "cross":("51451711872","2f10da7f5c7eb2fc1538a8a3f7ed7e3b91c4f63f",
             "181b86a284c552ad4282fd07cab3e236c7518eb07bae1c3fe7635862094d462f",compare_cross),
}


def load(name):
    def read(suffix):
        return json.loads((ROOT/f"{name}-{STUDIES[name][0]}-{suffix}.json").read_bytes())
    data = read("review")
    for g in "AB":
        data["samples"][g]["runs"] = [r for n in "1234" for r in read(g+n)]
    return data


def replay(name,data):
    run,rev,pin,compare = STUDIES[name]
    require(data["key"]==run+"-1" and data["rev"]==rev and fingerprint(data)==pin,"archive substitution")
    report = compare(data["samples"],rev,data["key"])
    require(same(report,data["decision"]),"review divergence")
    return report


def table(report):
    rows = {}
    for cell in sorted(report["pairs"]["A"]):
        rows[cell] = {}
        for arm in ARMS:
            group = [v for g in "AB" for v in report["pairs"][g][cell][arm]]
            rows[cell][arm] = dict(timely=sum(w["timely"] for w in group),
                protected=sum(len(w["protected"]) for w in group),
                retry=sum(w["retry"] for w in group),fit=[w["fit"] for w in group],
                median_cpu_ns=median(w["cpu_ns"] for w in group),
                full=sum(w["timely"]==180 for w in group))
    return rows


if __name__=="__main__":
    for name in STUDIES:
        report = replay(name,load(name))
        print(name,json.dumps(table(report),sort_keys=True))
        if name=="query":
            print(json.dumps(report["summary"],sort_keys=True))
