"""Recompute request-weighted P95 and paired deltas without importing Ray."""
from itertools import permutations
from statistics import median

from quota import require

ARMS = ("fixed4", "fixed16", "switch")
PHASES = ("steady", "peak", "return")
COLUMNS = ["queue", "first_token_ready_proxy", "complete"]


def replay(rows):
    require(isinstance(rows, list) and len(rows) == 54, "missing window")
    groups = {p: {a: [] for a in ARMS} for p in PHASES}
    stream = iter(rows)
    for rep, order in enumerate(permutations(ARMS)):
        for arm in order:
            for phase in PHASES:
                burst = 32 if phase == "peak" else 8
                width = {"fixed4": 4, "fixed16": 16, "switch": 16 if burst == 32 else 4}[arm]
                size = min(width, burst)
                row = next(stream)
                require(set(row) == {"rep", "arm", "phase", "burst", "width", "chunks_ns", "p95_ns"}
                        and type(row["rep"]) is int and type(row["burst"]) is int
                        and type(row["width"]) is int
                        and (row["rep"], row["arm"], row["phase"], row["burst"], row["width"])
                        == (rep, arm, phase, burst, width), "load plan")
                requests = []
                for chunk in row["chunks_ns"]:
                    require(len(chunk) == 3 and all(type(v) is int for v in chunk), "clock")
                    floor = requests[-1][2] if len(requests) % burst else 0
                    require(floor <= chunk[0] < chunk[1] < chunk[2], "queue order")
                    requests.extend([chunk] * size)
                require(len(requests) == 32, "request count")
                p95 = [sorted(col)[30] for col in zip(*requests)]
                require(all(type(v) is int for v in row["p95_ns"]) and p95 == row["p95_ns"],
                        "request P95 mismatch")
                groups[phase][arm].append(p95)
    result = {}
    for phase, arms in groups.items():
        result[phase] = {}
        for arm, values in arms.items():
            deltas = [x[2] - y[2] for x, y in zip(values, arms["fixed4"])]
            result[phase][arm] = dict(median_p95_ns=list(map(median, zip(*values))),
                                      paired_complete_delta_ns=median(deltas),
                                      faster_than_fixed4=sum(v < 0 for v in deltas))
    return result


def summarize(seq):
    data = seq["load_trial"]
    anchor = seq["portfolio"]["manifest"]
    require(data["schema"] == "cpu-load/v1" and data["columns"] == COLUMNS
            and data["checkpoint"] == anchor["checkpoint"]
            and data["workload"] == anchor["workload"]
            and data["requests_per_window"] == 32 and data["auto_promote"] is False
            and data["decision"] == "retest", "load provenance")
    return dict(windows=data["windows"], metrics=replay(data["windows"]),
                auto_promote=False, decision="retest")


def validate(data):
    require(set(data) == {"windows", "metrics", "auto_promote", "decision"}
            and data["auto_promote"] is False and data["decision"] == "retest"
            and data["metrics"] == replay(data["windows"]), "load summary")
