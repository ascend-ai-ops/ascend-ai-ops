"""Offline evidence checks for a dedicated, single-host, one-slot Ray runtime."""
import json
from pathlib import Path
import re
import sys

CASES = ("stop", "crash", "lost")


def released(owner, samples):
    if not samples:
        return False
    previous = -1
    for i, sample in enumerate(samples):
        if (sample["owner"] != owner or type(sample["elapsed_ns"]) is not int
                or sample["elapsed_ns"] <= previous or type(sample["alive"]) is not bool
                or type(sample["cpu"]) not in (float,int) or sample["cpu"] not in (0,1)):
            raise ValueError("invalid or unrelated exit observation")
        previous = sample["elapsed_ns"]
        if not sample["alive"] and sample["cpu"] == 1:
            if i != len(samples)-1:
                raise ValueError("observations after release")
            return True
    return False


def audit(data, revision):
    if (data["commit"] != revision or data["auto_promote"] is not False
            or data["cluster_cpu"] != 1 or [r["case"] for r in data["runs"]] != list(CASES)):
        raise ValueError("invalid experiment")
    baseline = data["reference"]
    if (baseline["version"] != 5 or baseline["exact_matches"] != 32
            or not re.fullmatch("[a-f0-9]{64}",baseline["digest"])
            or not 0 <= baseline["expected_reward"] <= 1):
        raise ValueError("bad baseline")
    summary = {}
    for r in data["runs"]:
        case = r["case"]
        first, second = r["owners"]
        if first == second or not all(x.isdigit() and int(x)>1 for x in (first,second)):
            raise ValueError("worker identity")
        cut = 3 if case == "lost" else 2
        if (r["prepared"] != 3 or r["before"] != 2 or r["durable"] != cut
                or r["terminal"] != {"stop":"denied","crash":"actor_lost","lost":"actor_lost"}[case]
                or not r["blocked"] or r["stale"] != "denied"
                or r["leases"] != [[first,1,"released"],[second,3,"released"]]
                or r["resumed"] != list(range(cut+1,5)) or r["evaluation"] != baseline):
            raise ValueError("wrong handover")
        for owner, proof in zip((first, second), (r["old_exit"],r["new_exit"])):
            if proof["busy"] != 0 or not released(owner, proof["polls"]):
                raise ValueError("missing release evidence")
        expected = [[i,first,1] if i<=cut else [i,second,3] for i in range(1,5)]
        if ([row[:3] for row in r["steps"]] != expected or len({r[3] for r in r["steps"]}) != 4
                or not all(re.fullmatch("[a-f0-9]{64}",row[3]) for row in r["steps"])):
            raise ValueError("unreconciled steps")
        summary[case] = dict(restored=cut, effective=len(expected),
                             old_exit_ns=r["old_exit"]["polls"][-1]["elapsed_ns"])
    return summary


if __name__ == "__main__":
    print(audit(json.loads(Path(sys.argv[1]).read_bytes()), sys.argv[2]))
