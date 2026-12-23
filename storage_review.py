"""Separate offline receipt checker. Does not import the allocator or runner."""
import json
from pathlib import Path
import sys


def check(data,commit):
    if (data["commit"] != commit or data["version"] != 1 or data["release"] is not False
            or data["archive"] != "f08bf68319a5b5aa550169481d0cd37b7e61ae95733bb55f3d51f42b1261410b"
            or data["capacity"] != [900,2400,12,75] or len(data["rounds"]) != 32):
        raise ValueError("source")
    wins = {"trainer":0,"replica":0}
    for i,row in enumerate(data["rounds"]):
        name = row["winner"]
        if name not in wins:
            raise ValueError("unknown order")
        wins[name] += 1
        other = "trainer" if name == "replica" else "replica"
        first,second = f"{name}-{i}",f"{other}-{i}"
        left = [[first,1,1,600,1600,8,50]]
        right = [[second,1,1,600,1600,8,50]]
        a = [[first,1,"41"]]
        both = sorted(a+[[second,1,"42"]])
        expected = [
            ("race",left,[]),("write-denied",left,a),("reuse-denied",left,a),
            ("drain",[],a),("handoff",right,both),("closed",[],both)]
        if row["trace"] != [dict(event=label,live=live,writes=writes)
                            for label,live,writes in expected]:
            raise ValueError(f"reservation, fence or handoff mismatch {i}")
    return dict(wins=wins,rounds=32,revoked_writes_blocked=32,premature_reuse_blocked=32,
                successful_handoffs=32,unique_commits=64,release=False)


if __name__ == "__main__":
    print(json.dumps(check(json.loads(Path("storage.json").read_bytes()),sys.argv[1])))
