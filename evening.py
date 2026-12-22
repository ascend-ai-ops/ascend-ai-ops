"""Operator evening peak. Logical deadlines, real CPU work, no customer data."""
import hashlib
import json
from math import ceil

TICKS = 24
LIMIT = {"alarm": 1, "api": 4, "train": 24}
ARMS = ("fifo", "priority", "paired", "balanced", "closing")


def trace(peak=7):
    rows = []
    for t in range(TICKS):
        for kind, count in (("api", 1), ("train", int(t % 2 == 0)),
                            ("alarm", 2 if peak <= t < peak + 4 else 0)):
            for _ in range(count):
                rows.append((len(rows), kind, t, t + LIMIT[kind]))
    return rows


def dispatch(waiting, arm, tick):
    if arm not in ARMS:
        raise ValueError(arm)
    if arm != "fifo":
        # Newly arrived alarms can still meet the deadline. Never drop late alarms.
        waiting.sort(key=lambda j: (j[1] != "alarm", j[1] == "alarm" and j[2] < tick,
                                    j[3], j[0]))
    protect_train = arm == "balanced" or (
        arm == "closing" and TICKS - tick <= LIMIT["api"])
    groups = []
    while waiting and len(groups) < 2:
        # A training step can use the second slot while a single API request
        # waits one tick for a compatible neighbour. Never defer an aged API.
        if (protect_train and waiting[0][1] == "api" and waiting[0][2] == tick
                and any(j[1] == "train" for j in waiting)):
            waiting.insert(0, waiting.pop(next(i for i,j in enumerate(waiting) if j[1] == "train")))
        first = waiting.pop(0)
        group = [first]
        if arm in ("paired", "balanced", "closing") and first[1] == "alarm" and waiting and waiting[0][1:3] == first[1:3]:
            group.append(waiting.pop(0))
        if arm in ("balanced", "closing") and first[1] == "api" and waiting and waiting[0][1] == "api":
            group.append(waiting.pop(0))
        groups.append(group)
    return groups


def replay(arm, jobs, execute, gate, reserve=None):
    waiting, receipts, held = [], [], []
    for tick in range(TICKS):
        waiting.extend(j for j in jobs if j[2] == tick)
        if not gate(tick, len(receipts)):
            # The normal allocator stays closed even when the reserve is used.
            reply = reserve(tick, waiting, receipts) if reserve else []
            if not reply:
                held.append(tick)
                continue
            ready = [j for j in waiting if j[1:3] == ("alarm", tick)]
            if (tick != 9 or len(ready) != 2
                    or reply != [(j[0], True) for j in ready]):
                raise ValueError("unconfirmed alarm reserve")
            waiting = [j for j in waiting if j not in ready]
            receipts.append([tick, 0, [j[0] for j in ready]])
            continue
        groups = dispatch(waiting, arm, tick)
        replies = execute(groups)
        if len(replies) != len(groups):
            raise ValueError("missing RPC")
        for worker, (group, reply) in enumerate(zip(groups, replies)):
            if [r[0] for r in reply] != [j[0] for j in group] or not all(r[1] is True for r in reply):
                raise ValueError("invalid response or quality regression")
            receipts.append([tick, worker, [r[0] for r in reply]])
    return audit(jobs, receipts, held, arm)


def audit(jobs, receipts, held, arm):
    done, used = {}, set()
    roster = {j[0]: j for j in jobs}
    for tick, worker, keys in receipts:
        if (type(tick) is not int or not 0 <= tick < TICKS or tick in held
                or type(worker) is not int or worker not in (0, 1) or (tick, worker) in used
                or not 1 <= len(keys) <= 2):
            raise ValueError("worker or capacity")
        used.add((tick, worker))
        for key in keys:
            if type(key) is not int or key not in roster or key in done:
                raise ValueError("duplicate or foreign job")
            if len(keys) > 1 and not (
                    (arm in ("paired", "balanced", "closing") and roster[key][1] == "alarm"
                     and roster[key][1:3] == roster[keys[0]][1:3])
                    or (arm in ("balanced", "closing") and roster[key][1] == roster[keys[0]][1] == "api")):
                raise ValueError("incompatible batch")
            done[key] = tick + 1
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
    return replay(arm, trace(peak), lambda groups: [[(j[0], True) for j in g] for g in groups],
                  lambda tick, completed: tick != 9)
