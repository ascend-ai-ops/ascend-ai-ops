"""Replay the transfer contract without the training, staging or ledger code."""
import json
from pathlib import Path
import re
import sys


def check(ok, why):
    if not ok:
        raise ValueError(why)


def sha(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)


def audit(data, revision):
    check(data["commit"] == revision and data["auto_promote"] is False, "revision or promotion")
    check(data["origin"] == "origin" and data["peer"] == ["restore", False]
          and data["peer"][1] is False, "filesystem probe")
    check(data["leases"] == [["origin",1,"released"],["restore",1,"released"],
                             ["restore",3,"released"]], "leases")
    rows = data["steps"]
    check([r[:3] for r in rows] == [[i,"origin",1] if i <= 3 else [i,"restore",3]
                                    for i in range(1,7)], "steps")
    roots = [r[3] for r in rows]
    check(len(set(roots)) == 6 and all(map(sha, roots)), "payload")
    manifests = data["manifests"]
    check(len(manifests) == 4 and dict(manifests[0], epoch=3) == manifests[1], "fresh transfer")
    trace = []
    for calls, (m, step) in enumerate(zip(manifests, [3,3,4,5])):
        check(m["step"] == step and m["root"] == roots[step-1]
              and m["epoch"] == (1 if calls == 0 else 3)
              and m["scope"] == ["blue","train-1"], "binding")
        size = m["size"]
        check(type(size) is int and 16384 < size <= 4194304, "size")
        count = (size+16383)//16384
        check(len(m["hashes"]) == count and all(map(sha,m["hashes"])), "parts")
        trace.append(["begin","ready",calls])
        if calls == 0:
            trace.extend([["begin","step",0],["put","scope",0],["put","step",0],["put","digest",0]])
        if calls == 1:
            trace.extend([["begin","epoch",1],["put","epoch",1],["run","missing",1]])
        trace.extend([["put","stored",calls]]*(count-1))
        if calls == 0:
            trace.extend([["put","duplicate",0],["run","missing",0]])
        trace.append(["put","stored",calls])
        if calls == 0:
            trace.extend([["damage","damaged",0],["run","disk",0],["put","stored",0]])
        trace.append(["run","computed",calls+1])
    check(trace == data["trace"], "transfer sequence or premature compute")
    expected = [[4, roots[3], 1, 2, 1, "denied", 3], [4, roots[3], 1, 3, 0, "denied", 3]]
    for i in (4,5,6):
        expected.extend([[i,roots[i-1],3,3,0,status,i] for status in ("committed","duplicate")])
    check(data["attempts"] == expected, "in-flight update or repeat charged")
    result = data["restored"]
    check(result == data["continuous"] and result["version"] == 7 and sha(result["digest"])
          and result["exact_matches"] == 32 and 0 <= result["expected_reward"] <= 1,
          "model divergence")
    return dict(computed=3+sum(row[1]=="computed" for row in trace), effective=len(rows),
                denied=2, duplicate=3, model=result["digest"], release=False)


if __name__ == "__main__":
    print(audit(json.loads(Path("shards.json").read_bytes()), sys.argv[1]))
