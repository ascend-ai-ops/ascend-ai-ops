"""Independent CPU restore check, anchored to the paired committed model sequence."""
from collections import Counter
import json
from pathlib import Path
import re
import sys
from lease_review import audit as review_lease


def audit(data,lease,sha):
    review_lease(lease,sha)
    if (data["commit"]!=sha or data["release"] is not False
            or data["inputs"]!=[r[3] for r in lease["steps"]]
            or str(data["producer"]) in [r[0] for r in lease["leases"]]):
        raise ValueError("unbound replay")
    models=data["models"]
    if (len(models)!=6 or len(set(models))!=6 or models[-1]!=lease["continuous"]["digest"]
            or not all(re.fullmatch("[0-9a-f]{64}",v) for v in models)):
        raise ValueError("reference")
    candidate=data["decision"]
    if (candidate["candidate"]!=["version","model","adam"] or candidate["release"] is not False
            or candidate["ambiguous_pairs"]!=2 or candidate["distinguishes"]!={"adam":2,"rng":0}):
        raise ValueError("missing discovery")
    totals=Counter()
    for phase,steps,modes in [("development",[2],["clean","reset","previous"]),
                               ("held",[3,4,5],["clean","reset","previous","moment","rate","rng"])]:
        if [(x["step"],x["mode"]) for x in data[phase]]!=[(s,m) for s in steps for m in modes]:
            raise ValueError("case coverage")
        for row in data[phase]:
            mode=row["mode"]
            step=row["step"]
            same=mode in ("clean","rng")
            if (row["expected"]!=models[step] or not re.fullmatch("[a-f0-9]{64}",row["resumed"])
                    or (row["expected"]==row["resumed"])!=same
                    or row["observations"]!=dict(version=True,model=True,adam=same,rng=mode!="rng")
                    or row["allowed"] is not (mode=="clean")):
                raise ValueError("outcome")
            if phase=="held":
                totals["baseline_false_accept"]+=int(not same)
                totals["candidate_false_accept"]+=int(not same and all(row["observations"][k] for k in candidate["candidate"]))
                totals["extra_state_holds"]+=int(same and not row["allowed"])
    return dict(totals,release=False)


if __name__=="__main__":
    print("RESUME",audit(json.loads(Path("resume.json").read_text()),
                         json.loads(Path("lease.json").read_text()),sys.argv[1]))
