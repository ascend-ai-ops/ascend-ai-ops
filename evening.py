"""Operator evening peak. Logical deadlines, real CPU work, no customer data."""
import hashlib
import json
from math import ceil

TICKS = 24
LIMIT = {"alarm": 1, "api": 4, "train": 24}
ARMS = ("fifo",)


def trace(peak=7):
    rows = []
    for t in range(TICKS):
        for kind, count in (("api", 1), ("train", int(t % 2 == 0)),
                            ("alarm", 2 if peak <= t < peak + 4 else 0)):
            for _ in range(count):
                rows.append((len(rows), kind, t, t + LIMIT[kind]))
    return rows


def rank(job, arm):
    if arm != "fifo":
        raise ValueError(arm)
    return job[0]


def replay(arm, jobs, execute, gate):
    waiting, receipts, held = [], [], []
    for tick in range(TICKS):
        waiting.extend(j for j in jobs if j[2] == tick)
        if not gate(tick, len(receipts)):
            held.append(tick)
            continue
        waiting.sort(key=lambda j: rank(j, arm))
        batch, waiting = waiting[:2], waiting[2:]
        replies = execute(batch)
        if [r[0] for r in replies] != [j[0] for j in batch] or not all(r[1] for r in replies):
            raise ValueError("invalid response or quality regression")
        receipts.extend((j[0], tick + 1) for j in batch)
    return audit(jobs, receipts, held)


def audit(jobs, receipts, held):
    done = dict(receipts)
    if (len(done) != len(receipts) or not set(done) <= {j[0] for j in jobs}
            or any(sum(t == i + 1 for _, t in receipts) > (0 if i in held else 2)
                   for i in range(TICKS))):
        raise ValueError("duplicate or over capacity")
    scores = {}
    for kind in LIMIT:
        latencies = []
        good = 0
        for key, k, born, deadline in jobs:
            if k != kind:
                continue
            if key in done and not born < done[key] <= TICKS:
                raise ValueError("impossible response")
            latencies.append(done[key] - born if key in done else TICKS + 1)
            good += key in done and done[key] <= deadline
        scores[kind] = dict(offered=len(latencies), on_time=good,
                            p95_ticks=sorted(latencies)[ceil(.95 * len(latencies)) - 1])
    return dict(trace=hashlib.sha256(json.dumps(jobs).encode()).hexdigest(),
                scores=scores, receipts=receipts, held=held, unfinished=len(jobs)-len(done))


def simulate(arm, peak=7):
    return replay(arm, trace(peak), lambda batch: [(j[0], True) for j in batch],
                  lambda tick, completed: tick != 9)
