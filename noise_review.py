"""Frozen A/A calibration and subsequent three-arm review, using integer nanoseconds."""
from itertools import permutations
import json
from pathlib import Path
from statistics import median
import sys

from clock_review import MS, p95, review, DEADLINE
from pressure import audit_signals, schedule

AA = ["mixed"] * 24
ARMS = ("mixed", "feedback", "protected")
BLOCKS = list(permutations(ARMS))
TEST = [arm for block in BLOCKS for arm in block]


def split():
    rows = []
    for start in range(0, 1800, 50):
        peak = 250 <= start < 400 or 1200 <= start < 1350
        rows.extend((t * MS, 16 if peak else 4)
                    for t in range(start, start + 50, 2 if peak else 25))
    return rows


def measurements(rows, order, timeline, floor=0):
    checked = review(dict(auto_promote=False, runs=rows), order=order, timeline=timeline)
    output = []
    for row, counts in zip(rows, checked):
        if row["arm"] == "protected" and not floor:
            raise ValueError("missing training target")
        limits = audit_signals(row, timeline, bounded=True, floor=floor)
        latency = [(n, t[2]-due) for t, (due,n) in zip(row["batches"], timeline)]
        output.append(dict(peak=p95([v for n,v in latency if n==16]),
                           quiet=p95([v for n,v in latency if n==4]),
                           late=sum(n for n,v in latency if v>DEADLINE),
                           steps=counts["steps"], pending=counts["pending_at_end"],
                           matches=row["final_eval"]["exact_matches"], limits=limits,
                           rescued=sum(m=="protect" for _,_,m in row["reads"]),
                           stale=any(m=="hold" for _,_,m in row["reads"])))
    return output


def thresholds(samples):
    if len(samples) != 24 or any(s["steps"] <= 0 for s in samples):
        raise ValueError("incomplete calibration")
    gaps = [abs(a["peak"]-b["peak"]) for a,b in zip(samples[::2], samples[1::2])]
    # Nearest rank 90th percentile of 12 absolute differences.
    return dict(gaps_ns=gaps, noise_ns=sorted(gaps)[10],
                target=(9*int(2*median(s["steps"] for s in samples))+19)//20)


def calibrate(rows):
    return thresholds(measurements(rows, AA, schedule("compressed")))


def decide(base, row, limits, *, placed=False):
    delta = base["peak"] - row["peak"]
    checks = dict(acted=placed or row["limits"] > 0,
                  noise=delta > limits["noise_ns"],
                  magnitude=10*delta > base["peak"],
                  progress=row["steps"] >= limits["target"] and 10*row["steps"] >= 9*base["steps"],
                  quiet=row["quiet"] <= base["quiet"],
                  service=row["late"] <= base["late"] and row["pending"] == 0,
                  quality=row["matches"] == base["matches"] == 32,
                  observed=not row["stale"])
    return dict(delta_ns=delta, failed=[k for k,v in checks.items() if not v],
                eligible=all(checks.values()))


def assess(report):
    if (report["auto_promote"] is not False or report["schema"] != "noise/v1"
            or len({r["checkpoint"] for r in report["aa"]+report["comparison"]}) != 1):
        raise ValueError("invalid study envelope")
    limits = calibrate(report["aa"])
    if limits != report["limits"]:
        raise ValueError("threshold changed after calibration")
    cells = measurements(report["comparison"], TEST, split(), limits["target"])
    groups = []
    for i, order in enumerate(BLOCKS):
        group = dict(zip(order, cells[3*i:3*i+3]))
        group["decisions"] = {a: decide(group["mixed"], group[a], limits) for a in ARMS[1:]}
        groups.append(group)
    return dict(limits=limits, groups=groups, release=False)


if __name__ == "__main__":
    data = json.loads(Path(sys.argv[1]).read_text())
    if data["commit"] != sys.argv[2]:
        raise ValueError("wrong revision")
    print(json.dumps(assess(data)))
