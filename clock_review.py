"""Reconstruct arrival cohorts from a fixed monotonic timeline. Times in ns."""
import math
from statistics import median

MS = 1_000_000
PHASE = 600 * MS
END = 3 * PHASE
DEADLINE = 20 * MS
ARMS = ("solo", "mixed", "guard")
PHASES = ("steady", "peak", "return")
ORDER = [ARMS[(rep+i) % 3] for rep in range(3) for i in range(3)]


def arrivals():
    return [(i * PHASE + offset, size) for i, (stride, size) in enumerate(
        ((20, 4), (4, 16), (20, 4))) for offset in range(0, PHASE, stride * MS)]


def p95(samples):
    return sorted(samples)[math.ceil(.95*len(samples))-1]


def review(data, *, order=ORDER, timeline=None):
    if data.get("auto_promote") is not False:
        raise ValueError("no automatic promotion")
    runs = data["runs"]
    if [r["arm"] for r in runs] != order or len({r["checkpoint"] for r in runs}) != 1:
        raise ValueError("unpaired run")
    table = []
    timeline = arrivals() if timeline is None else timeline
    for r in runs:
        rows, updates = r["batches"], r["updates"]
        if (len(rows) != len(timeline) or r["changed"] or r["mismatches"] != 0
                or r["matches"] != 32 or r["trainer_start"] != r["checkpoint"]
                or r["version"] != 1 + len(updates) or bool(updates) != (r["arm"] != "solo")
                or (r["arm"] == "solo") != (r["trainer_end"] == r["checkpoint"])):
            raise ValueError("invalid quality, checkpoint or work ledger")
        evaluation = r["final_eval"]
        if (evaluation["digest"] != r["trainer_end"] or evaluation["version"] != r["version"]
                or not 0 <= evaluation["exact_matches"] <= 32
                or not 0 <= evaluation["expected_reward"] <= 1
                or any(type(r[k]) is not int or r[k] <= 0 for k in ("trainer_cpu_ns","infer_cpu_ns"))):
            raise ValueError("training provenance")
        last = 0
        for (due, size), row in zip(timeline, rows):
            if (len(row) != 3 or not all(type(t) is int for t in row)
                    or not max(last, due) <= row[0] < row[1] < row[2]):
                raise ValueError("invalid inference clock")
            last = row[2]
        last = 0
        duration = 0
        for start, finish in updates:
            if (type(start) is not int or type(finish) is not int
                    or not last <= start < END or finish <= start):
                raise ValueError("invalid update clock")
            if (r["arm"] == "guard" and PHASE <= last < 2*PHASE
                    and start < min(2*PHASE, last + duration)):
                raise ValueError("peak guard missing")
            duration = finish - start
            last = finish
        if updates and not any(start < end and begin < finish
                               for start, finish in updates for begin, _, end in rows):
            raise ValueError("no wall-time overlap")
        result = {}
        for i, phase in enumerate(PHASES):
            lo, hi = i * PHASE, (i+1) * PHASE
            samples = [[t-due for t in row] for (due, size), row in zip(timeline, rows)
                       if lo <= due < hi for _ in range(size)]
            result[phase] = dict(requests=len(samples), p95_ns=list(map(p95, zip(*samples))),
                                 late=sum(s[2] > DEADLINE for s in samples),
                                 steps=sum(lo <= f < hi for _, f in updates))
        result["steps"] = sum(f < END for _, f in updates)
        result["overrun_steps"] = len(updates) - result["steps"]
        result["pending_at_end"] = sum(size for (_,size), row in zip(timeline,rows) if row[2] >= END)
        table.append(result)
    return table


def summary(data):
    table = review(data)
    out = {}
    for arm in ARMS:
        rows = [r for r, a in zip(table, ORDER) if a == arm]
        out[arm] = {p: dict(p95_ms=[round(median(col)/MS, 3)
                                    for col in zip(*(r[p]["p95_ns"] for r in rows))],
                            late=sum(r[p]["late"] for r in rows),
                            steps=[r[p]["steps"] for r in rows]) for p in PHASES}
        out[arm]["steps"] = [r["steps"] for r in rows]
        out[arm]["pending"] = sum(r["pending_at_end"] for r in rows)
    return out



def tradeoffs(data):
    """Pair by rotation block. Do not promote on speed alone."""
    values = review(data)
    pairs = []
    for j in range(0, len(ORDER), 3):
        arms = dict(zip(ORDER[j:j+3], values[j:j+3]))
        mixed, guard = arms["mixed"], arms["guard"]
        pairs.append(dict(
            peak_delta_ns=guard["peak"]["p95_ns"][2] - mixed["peak"]["p95_ns"][2],
            late_delta=sum(guard[p]["late"]-mixed[p]["late"] for p in PHASES),
            step_delta=guard["steps"]-mixed["steps"]))
    return dict(pairs=pairs, release=False)


if __name__ == "__main__":
    import json
    from pathlib import Path
    import sys
    data = json.loads(Path(sys.argv[1]).read_text())
    if data["commit"] != sys.argv[2]:
        raise ValueError("wrong run revision")
    print(json.dumps(dict(summary=summary(data), comparison=tradeoffs(data))))
