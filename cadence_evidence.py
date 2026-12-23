"""Recheck each measured replenishment period, raw burst samples and delivery decisions."""
import json
from pathlib import Path
from statistics import median

from alarm_review import require,same
from cut_review import fingerprint
from quota_cadence_review import compare

ROOT = Path(__file__).with_name("examples")


def load():
    def read(label):
        return json.loads((ROOT/f"cadence-51453799340-{label}.json").read_bytes())
    data = read("review")
    for g in "AB":
        data["samples"][g]["trials"] = [read(g+n) for n in "1234"]
    return data


def replay(data):
    require(data["key"]=="51453799340-1" and data["rev"]=="9e50fa100fd18c95b424633ee88468778b7a5aee"
            and fingerprint(data)=="07848f8c33ea47cd151e68e54b97525ba1c4d56d8e58c46df5ed0575dd66eb1e","different cadence archive")
    result = compare(data["samples"],data["rev"],data["key"])
    require(same(data["decision"],result),"different cadence outcome")
    return result


def table(report):
    rows = {}
    for g,pairs in report["pairs"].items():
        for p in ("10000","1000"):
            series = [w for by_arm in pairs.values() for w in by_arm[p]]
            rows[g+"/"+p] = dict(timely=sum(w["timely"] for w in series),
                protected=sum(len(w["protected"]) for w in series),full=sum(w["timely"]==180 for w in series),
                throttled=sum(w["nr_throttled"]>0 for w in series),
                late_throttled=sum(w["nr_throttled"]>0 and w["timely"]<180 for w in series),
                **{k:median(w[k] for w in series) for k in ("steps","duration_ns","cpu_ns","nr_periods",
                    "nr_throttled","throttled_usec","usage_usec","read_ns")})
    return rows


if __name__=="__main__":
    result = replay(load())
    print(json.dumps(table(result),sort_keys=True))
    print(json.dumps({k:v for k,v in result.items() if k!="pairs"},sort_keys=True))
