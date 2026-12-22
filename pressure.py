"""Feedback controller and frozen CPU trial schedule. All intervals in ns."""
from bisect import bisect_right

from clock_review import END, MS, DEADLINE, p95, review

ARMS = ("mixed", "guard", "feedback")
ORDER = [ARMS[(rep+i) % 3] for rep in range(3) for i in range(3)]
PEAKS = {"early": ((300, 900),), "split": ((200, 500), (1100, 1400))}
MAX_AGE = 50*MS


def schedule(name):
    return [(t*MS, size) for block in range(0, 1800, 20)
            for size in [16 if any(a <= block < b for a, b in PEAKS[name]) else 4]
            for t in range(block, block+20, 4 if size == 16 else 20)]


class Pressure:
    def __init__(self):
        self.high = False
        self.recent = []

    def observe(self, queued):
        self.recent = (self.recent + [queued])[-6:]
        if self.high:
            if len(self.recent) == 6 and max(self.recent) < MS//4:
                self.high = False
        elif sum(x >= MS//2 for x in self.recent[-4:]) >= 2:
            self.high = True
        return self.high


def audit_signals(row, timeline):
    # Rebuild state from the immutable batch clocks, without invoking the controller.
    published = row["published"]
    batches = row["batches"]
    if len(published) != len(timeline):
        raise ValueError("missing signal")
    states = [False]
    waits = []
    for i, ((due, _), (start, _, finish), sent) in enumerate(zip(timeline, batches, published)):
        if type(sent) is not int or sent < finish or (i+1 < len(batches) and sent > batches[i+1][0]):
            raise ValueError("publication clock")
        waits.append(start-due)
        hot = states[-1]
        if not hot and sorted(waits[-4:]+[0])[-2] >= 500000:
            hot = True
        elif hot and len(waits) >= 6 and all(w < 250000 for w in waits[-6:]):
            hot = False
        states.append(hot)
    events = row["reads"]
    updates = row["updates"]
    throttles = 0
    if row["arm"] != "feedback":
        if events:
            raise ValueError("control arm used feedback")
        return 0
    if len(events) != len(updates):
        raise ValueError("missing trainer read")
    for i, ((start, end), (at, count, mode)) in enumerate(zip(updates, events)):
        if type(at) is not int or type(count) is not int or at < end or count != bisect_right(published, at):
            raise ValueError("noncausal read")
        stale = at - (published[count-1] if count else 0) >= MAX_AGE
        expected = "hold" if stale else "limit" if states[count] else "run"
        if mode != expected:
            raise ValueError("incorrect throttle")
        resume = min(END, at + (end-start if mode == "limit" else 0))
        throttles += mode == "limit" and at < END
        if i+1 < len(updates) and (stale or updates[i+1][0] < resume):
            raise ValueError("early restart")
    return throttles


def assess(data):
    if data["auto_promote"] is not False or set(data["traces"]) != set(PEAKS):
        raise ValueError("unregistered traces")
    out = {}
    for name, rows in data["traces"].items():
        timeline = schedule(name)
        table = review(dict(auto_promote=False, runs=rows), order=ORDER, timeline=timeline)
        results = []
        for row, stats in zip(rows, table):
            count = audit_signals(row, timeline)
            peak = [t[2]-due for (due,size),t in zip(timeline,row["batches"]) if size == 16]
            quiet = [t[2]-due for (due,size),t in zip(timeline,row["batches"]) if size == 4]
            results.append(dict(peak=p95(peak), quiet=p95(quiet), steps=stats["steps"],
                                limits=count, pending=stats["pending_at_end"],
                                stale=sum(event[2]=="hold" for event in row["reads"]),
                                late=sum(size for (due,size),t in zip(timeline,row["batches"])
                                         if t[2]-due > DEADLINE)))
        pairs = []
        for i in range(0, 9, 3):
            group = dict(zip(ORDER[i:i+3], results[i:i+3]))
            base, test = group["mixed"], group["feedback"]
            group["floor"] = base["steps"] > 0 and test["steps"]*10 >= base["steps"]*9
            group["eligible"] = (group["floor"] and not test["stale"] and not test["pending"]
                                 and test["late"] <= base["late"] and test["peak"] < base["peak"]
                                 and test["quiet"] <= base["quiet"])
            pairs.append(group)
        out[name] = pairs
    return dict(pairs=out, release=False)


if __name__ == "__main__":
    import json
    from pathlib import Path
    import sys
    data = json.loads(Path(sys.argv[1]).read_text())
    if data["commit"] != sys.argv[2]:
        raise ValueError("wrong revision")
    print(json.dumps(assess(data)))
