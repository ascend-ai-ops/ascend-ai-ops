"""Reconstruct the consumer update and confusion counts without importing the generator."""
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import sys


def audit(data,sha):
    faults=("short","other_volume","other_mount","stale","damaged")
    if (data["commit"]!=sha or data["release"] is not False
            or Counter(tuple(r["faults"]) for r in data["held"])!=Counter([()]*4+list(combinations(faults,2)))
            or sorted(tuple(r["faults"]) for r in data["probe"])!=sorted([()]+[(f,) for f in faults])
            or sorted(tuple(r["faults"]) for r in data["first"])!=sorted([()]+[(f,) for f in faults[:3]])):
        raise ValueError("incorrect experiment")
    base=["path_ack","volume_match","mount_match","length_match"]
    if (data["first_proposal"]["candidate"]!=base or data["gap"]["candidate"] is not None
            or data["gap"]["ambiguous_pairs"]<1 or data["second_proposal"]["candidate"]!=base+["content_match"]
            or any(data[k]["release"] is not False for k in ("first_proposal","gap","second_proposal"))):
        raise ValueError("invalid proposal")
    counts=[dict(false_accept=0,false_reject=0) for _ in range(3)]
    for stage in ("first","probe","held"):
        for row in data[stage]:
            step,weight=row["step"],row["weight"]
            original=json.dumps({"step":step,"weight":weight},sort_keys=True)
            raw=row["payload"]
            try:
                state=json.loads(raw)
                resumed=[state["step"]+1,2*state["weight"]+state["step"]]
            except ValueError:
                resumed=None
            expected=[step+1,2*weight+step]
            flags=row["observations"]
            if (row["elapsed_ns"]<=0 or row["expected"]!=expected or row["resumed"]!=resumed
                    or row["bytes"][3]!=len(raw.encode()) or row["bytes"][0]!=len(original)
                    or flags!=dict(path_ack=True,volume_match="other_volume" not in row["faults"],
                        mount_match="other_mount" not in row["faults"],
                        length_match=row["bytes"][2]==len(original),content_match=raw==original)
                    or (resumed==expected)!= (not row["faults"])):
                raise ValueError("consumer mismatch")
            if stage=="held":
                for i,fields in enumerate([base[:1],base,base+["content_match"]]):
                    decision=all(flags[x] for x in fields)
                    if decision!=(resumed==expected):
                        counts[i]["false_accept" if decision else "false_reject"]+=1
    if counts!=data["calibration"]:
        raise ValueError("misreported scores")
    return counts


if __name__=="__main__":
    print("ANCHOR",audit(json.loads(Path("checkpoint.json").read_text()),sys.argv[1]))
