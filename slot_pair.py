"""Paired FIFO / bounded priority audit, including the method and objective controls."""
import json
from pathlib import Path
import sys

from slot_methods import evaluate
from slot_protocol import ARMS, MS, SLO, bounded_first, design, sha
from slot_review import audit, need, verify_queue


def check_pairs(raw,limit=1):
    last = 0
    counts = dict.fromkeys(ARMS,0)
    for case,control,test in zip(design(raw["seed"],raw["sample"]),raw["rows"],raw["priority_rows"]):
        for old,new in zip(control["trials"],test["trials"]):
            need("admissions" not in old and "admissions" in new,"queue mode")
            need(new.get("merge_limit",1)==limit and "merge_limit" not in old,"wrong batch limit")
            need(sha(old["training"]["result"])==sha(new["training"]["result"]),"changed training")
            arm = old["arm"]
            counts[arm] += verify_queue(new)
            first = bounded_first(arm,case,raw["sample"])
            for row in ((new,old) if first else (old,new)):
                need(last<row["begin"],"unpaired execution order")
                last = row["finish"]
    return counts


def stats(group,arm):
    cases = [row[arm] for _,row in group]
    return dict(misses=sum(x["miss"] for x in cases),
                priority=sum(x["priority"] for x in cases),
                late_training=sum(x["wait"]>SLO["train_wait_ms"]*MS for x in cases),
                updates=sum(x["updates"] for x in cases))


def merged(a,b,envelope,commit,run):
    return compare(a,b,envelope,commit,run,limit=2)


def compare(a,b,envelope,commit,run,limit=1):
    seal = dict(envelope)
    need(seal.pop("merge_limit",1)==limit,"unsealed batch limit")
    fixed = seal.pop("fixed")
    c,d = [dict(raw,rows=raw["priority_rows"]) for raw in (a,b)]
    fifo = evaluate(a,b,seal,fixed,commit,run)
    priority = evaluate(c,d,seal,fixed,commit,run)
    sites = {}
    for raw,modified in ((a,c),(b,d)):
        sample = raw["sample"]
        counts = check_pairs(raw,limit)
        old = audit(raw,seal,sample)
        new = audit(modified,seal,sample)
        sites[sample] = {}
        for arm in ARMS:
            base,test = stats(old,arm),stats(new,arm)
            ok = (test["priority"]==test["late_training"]==0 and
                  test["updates"]==len(new)*SLO["updates"] and test["misses"]<=base["misses"])
            sites[sample][arm] = dict(control=base,priority=test,overtakes=counts[arm],passed=ok)
    decisions = {}
    for arm in ARMS:
        rows = [site[arm] for site in sites.values()]
        improvement = any(r["priority"]["misses"]<r["control"]["misses"] or
                          r["control"]["priority"]>0 for r in rows)
        decisions[arm] = "review" if improvement and all(r["passed"] for r in rows) else "reject"
    return dict(fifo=fifo,priority=priority,sites=sites,decisions=decisions,release=False)


if __name__=="__main__":
    def read(name):
        return json.loads(Path("slot-"+name+".json").read_bytes())
    report = merged(read("a"),read("b"),read("seal"),*sys.argv[1:])
    print(json.dumps(report,indent=2))
