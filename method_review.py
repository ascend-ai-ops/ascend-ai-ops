"""Two independent holdout draws. This review cannot promote a live policy."""
from collections import Counter
from itertools import product
from pathlib import Path
import json
import sys

from holdout_review import audit
from proposal import propose


def crosscheck(data):
    expected=[[a,b+4,c+8,16] for a,b,c in product(range(4),range(4),range(8)) if (a+b+c)%4==0]
    for trial in data["runs"]:
        d=trial["receipt"]
        if d["rows"]!=expected:
            raise ValueError("input rows")
        events=d["gc_events"]
        if len(events)%2:
            raise ValueError("partial collection")
        pairs=list(zip(events[::2],events[1::2]))
        last=0
        for a,b in pairs:
            if not (a[1]=="start" and b[1]=="stop" and a[2]==b[2] and last<=a[0]<=b[0]):
                raise ValueError("collection clock")
            last=b[0]
        if d["gc_mode"]=="defer":
            starts=[x["start"] for x in d["runs"]]
            for r,end in zip(d["runs"],starts[1:]+[last+1]):
                begin=r["start"]
                done=begin+max(r["records"][-1][2],r["training"]["updates"][-1][1])
                if (any(a[0]<done and b[0]>begin for a,b in pairs)
                        or not any(a[2]==2 and done<=a[0]<=b[0]<end for a,b in pairs)):
                    raise ValueError("deferred collection absent or inside work")


def compare(samples,seal,sha,run,*,include_draws=False):
    if len(samples)!=2 or len({d["seed"] for d in samples})!=2 or seal!=propose():
        raise ValueError("independent draws or proposal required")
    checks=[]
    for d in samples:
        check=audit(d,sha,run)
        crosscheck(d)
        checks.append(check)
    totals={}
    votes=[]
    for key in ("P0","P1"):
        windows=[row[key] for check in checks for row in check["pairs"]]
        wins=sum(x["win"] for x in windows)
        elapsed=sum(cost[key] for check in checks for cost in check["elapsed"].values())
        totals[key]=dict(strategy=seal["selected"][key],wins=wins,
                         veto_windows=sum(bool(x["veto"]) for x in windows),
                         veto_types=dict(Counter(k for x in windows for k in x["veto"])),
                         total=len(windows),container_ns=elapsed,
                         ns_per_win=elapsed//wins if wins else None,
                         rollback="S0" if any(c["strategies"][key]["strategy"]!="retest"
                                              for c in checks) else None)
    for c in checks:
        paired=Counter((int(x["P1"]["win"])-int(x["P0"]["win"])) for x in c["pairs"])
        votes.append(dict(better=paired[1],tied=paired[0],worse=paired[-1],
                          delta=(paired[1]-paired[-1])/len(c["pairs"])))
    result=dict(totals=totals,paired=votes,method="retain-P0",release=False)
    if include_draws:
        result["draws"]=checks
    return result


if __name__=="__main__":
    folder=Path(sys.argv[1])
    load=lambda name: json.loads((folder/name).read_bytes())
    print(json.dumps(compare([load("held-a/held.json"),load("held-b/held.json")],
                             load("seal/seal.json"),sys.argv[2],sys.argv[3]),indent=2))
