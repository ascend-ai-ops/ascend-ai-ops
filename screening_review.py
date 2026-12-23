"""Reconstruct stop boundaries and costs without calling the online screening policy."""
from math import isfinite
import re

from restart_review import require, same


def validate(rows):
    for n,row in enumerate(rows,2):
        require(set(row)=={"reference","adam","rng"},"observation schema")
        ref = row["reference"]
        require(set(ref)=={"digest","version","expected_reward","exact_matches"} and
                type(ref["version"])==int and ref["version"]==n and
                type(ref["exact_matches"])==int and 0<=ref["exact_matches"]<=32 and
                type(ref["expected_reward"])==float and isfinite(ref["expected_reward"]) and
                0<=ref["expected_reward"]<=1 and all(isinstance(item,str) and
                re.fullmatch("[0-9a-f]{64}",item) for item in (ref["digest"],row["adam"],row["rng"])),
                "incomplete state")


def costs(stamps,count,total):
    require(len(stamps)==count+1 and type(total)==int and total>0,"duration count")
    last = [0,0]
    for entry in stamps:
        require(len(entry)==2 and all(type(x)==int and x>y for x,y in zip(entry,last)),"invalid clocks")
        last = entry
    require(last[0]<=total,"exceeded measurement interval")
    return dict(updates=count,wall_ns=last[0],cpu_ns=last[1],
                setup_ns=stamps[0][0],after_setup_ns=last[0]-stamps[0][0])


def candidate_check(reference,candidate):
    obs = candidate["cpu"]["calibration"]
    require(1<=len(obs)<=4,"observation count")
    validate(obs)
    first = next((i for i,(r,t) in enumerate(zip(obs,reference),1) if not same(r,t)),None)
    require(len(obs)==(first or 4),"unjustified stop")
    measured = costs(candidate["elapsed"],len(obs),candidate["container_ns"])
    return dict(measured,first_mismatch=first,container_ns=candidate["container_ns"])


def study(reference,record):
    require(record["protocol"]=="one-change-v1" and record["release"] is False and
            same(record["cap"],4) and len(record["pairs"])==12 and len(reference)==4,"study design")
    validate(reference)
    specs = [("clean",0),("rng",1),("rng",2),("rng",3),("rng",4),("adam",4)]
    totals = {"full":{},"prefix":{}}
    misses = {"first":0,"edges":0,"full":0,"prefix":0}
    previous = 0
    seen = {}
    for j,r in enumerate(record["pairs"]):
        batch,pos = divmod(j,6)
        i = pos if batch==0 else 5-pos
        kind,step = specs[i]
        order = ["prefix","full"] if (i+batch)%2 else ["full","prefix"]
        require(same([r[k] for k in ("kind","step","batch","position","order")],
                     [kind,step,batch,pos,order]) and set(r["runs"])==set(order),"paired design")
        complete = r["runs"]["full"]["rows"]
        require(len(complete)==4,"incomplete control")
        validate(complete)
        if batch==0:
            seen[i] = complete
        else:
            require(same(complete,seen[i]),"counterbalanced replay changed")
        changed = []
        for n,(actual,expected) in enumerate(zip(complete,reference),1):
            diff = [key for key in expected if not same(actual[key],expected[key])]
            require(diff==([kind] if n==step else []),"uncontrolled state change")
            if diff:
                changed.append(n)
        # Labels come from the complete independent execution, never the short decision.
        if changed:
            misses["first"] += int(1 not in changed)
            misses["edges"] += int(not {1,4}.intersection(changed))
        stop = changed[0] if changed else 4
        for mode in order:
            x = r["runs"][mode]
            require(type(x["start"])==type(x["end"])==int and previous<x["start"]<x["end"],
                    "overlap or reordered runs")
            previous = x["end"]
            size = 4 if mode=="full" else stop
            require(same(x["rows"],complete[:size]),"inconsistent prefix")
            metrics = costs(x["elapsed"],size,x["end"]-x["start"])
            for k,v in metrics.items():
                totals[mode][k] = totals[mode].get(k,0)+v
            misses[mode] += int(bool(changed) and same(x["rows"],reference[:size]))
    return dict(cases=6,paired=12,invalid=10,false_accept=misses,costs=totals,release=False)
