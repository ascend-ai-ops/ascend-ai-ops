"""Offline only. Emit review questions, never modify the scorer or pass holdout IDs to proposers."""
from collections import Counter
import json

from alarm_review import require
from proposal_replay import load,replay

QUESTIONS = {
    "protected": "Do gains in protected completions conceal other protected requests missing their deadline?",
    "tenant": "Does higher total delivery hide a loss for an individual tenant?",
    "delivery": "Can output counts improve while customer-visible deliveries fall?",
}


def conflicts(parent,child):
    require(len(parent["tenants"])==len(child["tenants"])==2 and
            all(sum(row["tenants"])==row["timely"] and len(row["protected"])==len(set(row["protected"]))
                for row in (parent,child)),"incomparable deliveries")
    a,b = (set(row["protected"]) for row in (parent,child))
    if len(b)>=len(a) and a-b:
        yield "protected"
    if child["timely"]>=parent["timely"] and any(y<x for x,y in zip(parent["tenants"],child["tenants"])):
        yield "tenant"
    if child["produced"]>=parent["produced"] and child["timely"]<parent["timely"]:
        yield "delivery"


def propose(report):
    counts = Counter()
    for draw in report["evidence"].values():
        for row in draw.values():
            for method in ("P0","P1"):
                for reason in conflicts(row["S0"],row[method]):
                    require(reason in row["votes"][method]["veto"],"unreviewed conflict")
                    counts[reason] += 1
    return [dict(reason=k,question=QUESTIONS[k],occurrences=counts[k],status="needs-review",
                 new_draw_required=True,release=False) for k in sorted(counts)]


if __name__=="__main__":
    print(json.dumps(propose(replay(load())),sort_keys=True))
