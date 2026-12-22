"""Review matched peak trials without Torch or Linux dependencies."""
from itertools import permutations
import json
from pathlib import Path
import sys
from clock_review import p95, DEADLINE
from noise_review import AA, split, measurements, thresholds, decide

ARMS = ("mixed", "feedback", "pinned")
BLOCKS = list(permutations(ARMS))
TEST = [a for block in BLOCKS for a in block]


def summarize(row, pool, timeline):
    mask = pool[:1] if row["arm"] == "pinned" else pool
    if row["train_mask"] != mask or row["infer_mask"] != mask:
        raise ValueError("wrong placement")
    counters, cpu = row["counters"], row["batch_cpu"]
    if (len(counters) != len(timeline)+1 or len(cpu) != len(timeline)
            or any(len(c) != 2 or any(type(x) is not int or x < 0 for x in c) for c in counters)
            or any(type(x) is not int or x <= 0 for x in cpu)
            or sum(cpu) > row["infer_cpu_ns"]):
        raise ValueError("incomplete CPU ledger")
    waits, wall, demand = [], [], []
    late_throttle = late_wait = 0
    for i, ((due,n), (start,_,end)) in enumerate(zip(timeline, row["batches"])):
        count, us = (x-y for x,y in zip(counters[i+1], counters[i]))
        if count < 0 or us < 0:
            raise ValueError("counter reset")
        if end-due > DEADLINE:
            late_throttle += n * (count > 0)
            late_wait += n * (start-due > DEADLINE)
        if n == 16:
            waits.append(start-due)
            wall.append(end-start)
            demand.append(cpu[i])
    return dict(wait_ns=p95(waits), wall_ns=p95(wall), cpu_ns=p95(demand),
                throttled=counters[-1][0]-counters[0][0],
                throttled_us=counters[-1][1]-counters[0][1],
                late_with_throttle=late_throttle, late_before_decode=late_wait)


def assess(report):
    pool = report["pool"]
    if (report["schema"] != "pulse/v1" or report["auto_promote"] is not False
            or report["quota"] != ["10000", "10000"] or len(pool) < 2
            or any(type(i) is not int or i < 0 for i in pool) or pool != sorted(set(pool))
            or len({r["checkpoint"] for r in report["aa"] + report["comparison"]}) != 1):
        raise ValueError("invalid placement study")
    timeline = split()
    limits = thresholds(measurements(report["aa"], AA, timeline))
    if limits != report["limits"]:
        raise ValueError("threshold changed")
    for row in report["aa"]:
        summarize(row, pool, timeline)
    rows = report["comparison"]
    cells = measurements(rows, TEST, timeline)
    for cell, row in zip(cells, rows):
        cell.update(summarize(row, pool, timeline))
    groups = []
    for i, order in enumerate(BLOCKS):
        group = dict(zip(order, cells[3*i:3*i+3]))
        base = group["mixed"]
        group["impossible"] = base["peak"] <= limits["noise_ns"]
        group["decisions"] = {}
        for arm in ARMS[1:]:
            # Placement is a verified action, independent of training pauses.
            group["decisions"][arm] = decide(base, group[arm], limits, placed=arm=="pinned")
        groups.append(group)
    return dict(limits=limits, groups=groups, release=False)


if __name__ == "__main__":
    report = json.loads(Path(sys.argv[1]).read_bytes())
    if report["commit"] != sys.argv[2]:
        raise ValueError("wrong revision")
    print(json.dumps(assess(report)))
