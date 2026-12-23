"""Replay the paired calibration and count how often isolated progress mispredicts service."""
from collections import Counter
import json
from pathlib import Path
from statistics import median

from alarm_review import require,same
from cut_review import fingerprint
from learning_review import LABELS,review

ROOT = Path(__file__).with_name("examples")
RUN = "51462576293"
REV = "92ccaad67283cab5b7eac3b31821acd45d56b570"
PIN = "6272dc45479bdb7cd356a321d612571fd6743d42111e93a119450efaa3030730"


def load():
    def read(label):
        return json.loads((ROOT/f"learning-run-{RUN}-{label}.json").read_bytes())
    return dict(read("review"),samples={g:read(g) for g in LABELS})


def replay(data):
    require(data["rev"]==REV and data["key"]==RUN+"-1" and fingerprint(data)==PIN,"different calibration")
    result = review(data["samples"],REV,data["key"])
    require(same(result,data["decision"]),"different review")
    return result


def summarize(result):
    floor = result["minimum"]
    totals = Counter()
    hosts = {}
    for g,r in result["hosts"].items():
        pairs = r["pairs"]
        counts = Counter()
        for p in pairs:
            ready = p["alone"]>=floor
            trained = p["mixed"]>=floor
            joint = trained and p["deadlines"]
            counts.update(pairs=1,alone=ready,mixed=trained,joint=joint,
                          false_accept=ready and not joint,false_reject=not ready and joint,
                          late_after_training=ready and trained and not joint,
                          timely=p["timely"],protected=p["protected"])
        require(counts["joint"]==r["complete"],"wrong joint count")
        totals.update(counts)
        hosts[g] = dict(counts,median_loss=r["median_loss"],categories=r["counts"],
                        ranges={k:[min(p[k] for p in pairs),max(p[k] for p in pairs)] for k in ("alone","mixed")})
    return dict(hosts=hosts,totals=dict(totals),release=False)


def evidence(data):
    result = summarize(replay(data))
    for g,sample in data["samples"].items():
        mixed = [w for t in sample["trials"] if t["receipt"]["mode"]=="free" for w in t["receipt"]["runs"]]
        waits = [w["threads"][1]["infer"]["sched"][1]-w["threads"][0]["infer"]["sched"][1] for w in mixed]
        throttled = sum(w["stats"][1][3]["nr_throttled"]>w["stats"][0][3]["nr_throttled"] for w in mixed)
        result["hosts"][g].update(median_wait_ns=median(waits),throttled=throttled)
    return result


if __name__=="__main__":
    print(json.dumps(evidence(load()),sort_keys=True))
