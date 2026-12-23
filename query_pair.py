"""Compare two implementations of the same causal Harness decoder on both runtimes."""
from collections import Counter
from itertools import product
import json
from pathlib import Path
import sys

from alarm_review import require,same
from clock_review import DEADLINE
from proposal_replay import order
from rollback_cross import ARMS
from rollback_cross_review import audit

RAY = "5b1b39b079f189e830ed52cd568a0e752c3c2d6c"


def validate_commands(commands,decoder="last"):
    require(decoder in ("last","table"),"unknown implementation")
    expected = [[a,b] for held in (False,True) for a,b,c in product(range(4),range(4),range(8))
                if ((a+b+c)%4==0)==held]
    require(same(commands,{m+"/"+e:expected for m in ("decoder",decoder) for e in ("torch","ort")}),
            "changed full-corpus command")


def score(reference,candidate):
    veto = []
    if set(reference["protected"])-set(candidate["protected"]):
        veto.append("protected")
    if any(a>b for a,b in zip(reference["tenants"],candidate["tenants"])):
        veto.append("tenant")
    if reference["retry"]>candidate["retry"]:
        veto.append("retry")
    if candidate["steps"]*10<reference["steps"]*9:
        veto.append("learning")
    if candidate["p95_ns"]>DEADLINE or candidate["timely"]<180:
        veto.append("deadline")
    saved = 10*candidate["cpu_ns"]<=9*reference["cpu_ns"]
    return dict(veto=veto,saved=saved,win=saved and not veto)


def compare(samples,rev,key):
    require(set(samples)=={"A","B"} and len({v["host"] for v in samples.values()})==2
            and len({v["seed"] for v in samples.values()})==2,"not independent jobs")
    decision = order()
    evidence,summary = {},{}
    for g,r in samples.items():
        require(r["ray"]==RAY,"unapproved Ray Harness")
        validate_commands(r["commands"])
        evidence[g] = audit(r,rev,key,g,decision,decoder_pair=True)
    for engine in ("torch","ort"):
        votes = []
        for g,rows in evidence.items():
            for arm in ARMS:
                ref,new = rows["decoder/"+engine][arm],rows["last/"+engine][arm]
                require(len(ref)==len(new)==2,"missing replication")
                votes.extend(score(a,b) for a,b in zip(ref,new))
        summary[engine] = dict(windows=len(votes),saved=sum(v["saved"] for v in votes),
            wins=sum(v["win"] for v in votes),veto=dict(Counter(k for v in votes for k in v["veto"])),
            decision="retest" if all(v["win"] for v in votes) else "keep-reference")
    return dict(pairs=evidence,summary=summary,release=False)


if __name__=="__main__":
    result = compare({g:json.loads(Path("query-"+g+".json").read_bytes()) for g in "AB"},*sys.argv[1:])
    print(json.dumps(result["summary"],sort_keys=True))
    Path("query-review.json").write_text(json.dumps(result,sort_keys=True))
