"""Independently match head scrapes to the worker registry and sandbox ledger."""
import json

from quota import require, verify_telemetry

INDEXES = (0, 2, 4, 6, 8, None, 8, 8, 10, 12, 14, 16, None)
EXPECTED = dict(schema="cpu-peer-monitor/v1", scope="head-to-worker", windows=8,
                samples=13, matched=11, unavailable=2, holds=3, recovery_samples=2,
                stopped=True, auto_promote=False)


def validate(facts):
    require(json.dumps(facts, sort_keys=True) == json.dumps(EXPECTED, sort_keys=True),
            "unexpected peer monitor summary")
    return facts


def summarize(seq, workers):
    verify_telemetry(seq)
    local = seq["telemetry"]["frames"]
    data = seq["peer_monitor"]
    head, worker = workers
    require(set(data) == {"schema", "scope", "observer", "node", "actor", "frames",
                          "decisions", "windows", "stopped"}, "peer fields")
    require(head["role"] == "learner" and worker["role"] == "rollout"
            and head["container"] != worker["container"]
            and data["observer"] == head["node"] != worker["node"]
            and data["node"] == worker["node"] == seq["harness"]["node"]
            and data["actor"] == seq["harness"]["actor"]
            and data["actor"] not in (head["actor"], worker["actor"]), "peer provenance")
    frames = data["frames"]
    require(len(frames) == len(INDEXES), "peer coverage")
    decisions = []
    last, missing, needed = 0, 0, 0
    for frame, i in zip(frames, INDEXES):
        require(type(frame) is list and len(frame) == 3 and type(frame[0]) is int
                and frame[0] > last, "peer clock")
        last = frame[0]
        if i is None:
            require(frame[1:] == [None, None], "unavailable target")
            missing += 1
            needed = 2
        else:
            require(json.dumps(frame[1:]) == json.dumps(local[i][1:]), "peer mismatch")
            needed = max(needed - 1, 0)
        decisions.append("hold" if needed else "allow")
    require(data["decisions"] == decisions, "admission mismatch")
    return validate(dict(schema=data["schema"], scope=data["scope"], windows=data["windows"],
                         samples=len(frames), matched=len(frames)-missing, unavailable=missing,
                         holds=decisions.count("hold"), recovery_samples=2,
                         stopped=data["stopped"], auto_promote=False))
