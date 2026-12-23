"""Turn retained matched losses into a fixed, counterbalanced CPU investigation."""
import json
from pathlib import Path
from random import Random
import sys

from delivery_pressure import ARMS,confirmed_contract,pressure_schedule
from slot_protocol import MS,sha
from slot_review import need

TRIAL = ARMS+("borrow",)
from irregular import ARMS as IRREGULAR
from proof_pipeline import EXTENDED as PIPELINE
SUPPORTED = TRIAL+("guarded",)+IRREGULAR+PIPELINE
PRIOR = "51383318094"
DESIGN = "48dc68c900ef684df4616e7ba08f4ca14d1131d47ffda0197951c7567c9cbf46"
# Two unaffected permission controls preserve both expiry modes and stale replies.
CONTROLS = ((7,"revocation"),(133,"rollback"))


def derive(source):
    from pressure_questions import losses
    cases = list(pressure_schedule(source["seed"]))
    questions = list(losses(source))
    experiments = []
    for item in questions:
        n = item["window"]
        c = cases[n-1]
        need(item["approval_required"] and item["release"] is False and
             item["probe"] in ("reverse_arm_order","repeat_without_hold"),"wrong investigation")
        for hold in (True,False):
            experiments.append(dict(original=n,target=item["index"],off=not hold,
                name=c["site"]+("_held" if hold else "_clear"),case=c))
    for n,label in CONTROLS:
        experiments.append(dict(original=n,target=16,off=False,name=label,case=cases[n-1]))
    return dict(questions=questions,experiments=experiments)


def retest_contract(commit,run,plan):
    need(sha(plan)==DESIGN,"wrong investigation plan")
    return dict(confirmed_contract(commit,run),modes=list(TRIAL),prior=PRIOR,plan=plan,
                repeats=6,copies=6,ordinary_in_secondary=1,scope="offline-cpu-only")


def blocks(seed,fixed):
    plans = fixed["plan"]["experiments"]
    rng = Random(seed)
    # Three forward/reverse pairs per stratum, randomized as blocks.
    rows = []
    for plan in plans:
        for rep in range(3):
            order = list(TRIAL)
            rng.shuffle(order)
            for reverse in (False,True):
                rows.append((plan,rep,reverse,list(reversed(order)) if reverse else order))
    rng.shuffle(rows)
    for block,(plan,rep,reverse,order) in enumerate(rows):
        base = plan["case"]
        for policy in order:
            yield dict(base,mode=policy,block=block,repeat=rep,reverse=reverse,
                       target=plan["target"],stratum=plan["name"],ms=0 if plan["off"] else base["ms"])


def target_record(case,row):
    i = case["target"]
    entry = row["events"][i]
    due = row["begin"]+10*i*MS
    cutoff = due+25*MS
    phase = next((k for k in ("returned","enqueued","started","writing","finished")
                  if k in entry and entry[k]>cutoff),None)
    taken = entry["state"]=="accept"
    return dict(target_miss=int(not taken or phase is not None),
                target_late_claim=int(not taken or entry["accounted"]>cutoff),
                target_write_late=int(phase=="finished"),target_queue_late=int(phase=="started"),
                target_nonarrival=int(not taken),forward_windows=int(not case["reverse"]))


def verdict(strata,totals,orders,arms=TRIAL):
    result = {}
    for arm in ("adaptive","borrow","guarded") if "guarded" in arms else ("adaptive","borrow"):
        parents = ("shared",) if arm=="adaptive" else ("shared","adaptive")
        reasons = []
        if not totals[arm]["diverted"] or (arm in ("borrow","guarded") and not totals[arm]["borrowed"]):
            reasons.append("unexercised")
        for metric in ("priority_missed","posted_priority_late","posting_crossed","train_late"):
            if totals[arm][metric]:
                reasons.append(metric)
        for parent in parents:
            if totals[arm]["late"]+totals[arm]["unserved"]>=totals[parent]["late"]+totals[parent]["unserved"]:
                reasons.append("no delivery gain over "+parent)
            for label,cell in strata.items():
                for field in ("priority_missed","ordinary_missed","train_late","target_miss","target_late_claim"):
                    if cell[arm][field]>cell[parent][field]:
                        reasons.append("/".join((parent,label,field)))
        result[arm] = dict(status="reject" if reasons else "review",reasons=reasons,
                           restore="shared",release=False)
    for cell in strata.values():
        need(set(cell)==set(arms) and all(v["windows"]==6 and v["probes"]==6 for v in cell.values()),
             "incomplete probe")
    need(len(strata)==6 and len(orders)==18 and
         all(set(pair)=={False,True} and pair[False]==pair[True][::-1] for pair in orders.values()),
         "unbalanced order")
    return result


if __name__=="__main__":
    from pressure_archive import capture,TEST
    need(TEST[0]==PRIOR,"prior")
    plan = derive(capture(TEST,"confirmed")[1])
    fixed = retest_contract(*sys.argv[1:],plan)
    Path("slot-seal.json").write_text(json.dumps(fixed,sort_keys=True)+"\n")
    print(sha(plan))
