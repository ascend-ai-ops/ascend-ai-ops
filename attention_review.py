"""Independent review of paired last-query and compiled attention trials."""
import json
from pathlib import Path
import sys

from alarm_review import require,same
from attention_plan import ENGINES,METHODS,RAY,SEED,TTL_NS,sequence,reasons
from clock_review import DEADLINE
from cut_review import fingerprint
from forecast_evidence import PIN
from forecast_review import CONTRACT,fits
from learning_draw import LABELS
from learning_review import measurements
from proposal_replay import order


def audit_stage(d,label,rev,key,held,decision):
    require(d["label"]==label and d["rev"]==rev and d["key"]==key and d["ray"]==RAY
            and type(d["seed"])==int and 0<=d["seed"]<2**52 and (d["seed"]!=SEED)==held
            and len(d["host"])==64 and len(d["trials"])==2,"experiment scope")
    pairs,graphs = {},{}
    prev = d["sampled_ns"]
    for mode,t in zip(sequence(label,held),d["trials"]):
        r = t["receipt"]
        c = r["compile"]
        require(0<prev<t["start"] and c["variant"]==mode and len(c["source"])==len(c["graph"])==64
                and c["buffers"]==(259760 if mode=="table" else 0) and c["graph_bytes"]>c["buffers"]
                and 0<c["prepare_ns"] and 0<c["export_ns"]
                and c["prepare_ns"]+c["export_ns"]<r["end"]-r["begin"],"compile or order")
        prev = t["stop"]
        sub = dict(d,trials=[t])
        group = measurements(sub,["free"],decision,decoder=mode)
        pairs[mode] = {arm:x["free"][0] for arm,x in group.items()}
        w = r["runs"][0]
        graphs[mode] = dict(graph=c["graph"],model=w["checkpoint"],size=c["graph_bytes"])
        current = dict(source=c["source"],initial=w["initial"],mask=r["cpus"],limit=r["limit"],quota=r["quota"])
        if len(pairs)==1:
            scope = current
        require(same(current,scope),"different weights or budget")
    require(graphs["last"]["graph"]!=graphs["table"]["graph"] and d["topology"]["model"]
            and d["topology"]["threads"]>=len(scope["mask"]) and d["topology"]["cores"]>0,"invalid device")
    return pairs,dict(scope,graphs=graphs,host=d["host"],topology=d["topology"])


def independent(a,b):
    # Reconstruct eligibility and both selection rules without calling the proposer.
    viable = []
    for mode,r in (("last",a),("table",b)):
        if (r["steps"]<CONTRACT["minimum_steps"] or r["timely"]!=180 or r["p95_ns"]>DEADLINE
                or not set(a["protected"])<=set(r["protected"]) or any(u>v for u,v in zip(a["tenants"],r["tenants"]))
                or r["steps"]*10<a["steps"]*9 or any(10*r[k]>11*a[k] for k in ("peak","elapsed"))
                or (mode=="table" and 10*r["cpu_ns"]>9*a["cpu_ns"])):
            continue
        stress = r["duration_ns"]*10+r["cpu_ns"]*5+r["infer"]["wait_ns"]*4
        viable.append((mode,r["duration_ns"],stress))
    safe = [v for v in viable if v[2]<=10*DEADLINE]
    return dict(plain=min(viable,key=lambda x:x[1])[0] if viable else None,
                reserve=min(safe,key=lambda x:x[2])[0] if safe else None)


def assess(ticket,later,label,rev,key,decision):
    early = ticket["early"]
    pre,scope = audit_stage(early,label,rev,key,False,decision)
    plan = {k:independent(pre["last"][k],pre["table"][k]) for k in pre["last"]}
    require(ticket["parent"]==PIN and ticket["source"]==fingerprint(early) and same(ticket["proposal"],plan)
            and ticket["release"] is False and later["sealed"]==fingerprint(ticket),"changed recommendation")
    target,active = audit_stage(later,label,rev,key,True,decision)
    require(same(active,scope),"different target allocation")
    require(early["trials"][-1]["stop"]<ticket["issued_ns"]<later["sampled_ns"]
            and later["trials"][-1]["stop"]-early["trials"][0]["stop"]<TTL_NS,"late or unsealed")
    results = []
    for arm,plans in plan.items():
        a,b = target["last"][arm],target["table"][arm]
        veto = reasons(a,b)
        valid = {"last":fits(a),"table":not veto}
        results.append(dict(arm=arm,choice=plans,available=valid,veto=veto,
                            metrics={m:dict(steps=r["steps"],timely=r["timely"],protected=len(r["protected"]),
                                            cpu_ns=r["cpu_ns"],burst_ns=r["duration_ns"],wait_ns=r["infer"]["wait_ns"],
                                            elapsed=r["elapsed"],peak=r["peak"],p95_ns=r["p95_ns"])
                                     for m,r in (("last",a),("table",b))}))
    return results


def grade(rows,method):
    selected = [(r,r["choice"][method]) for r in rows]
    return dict(accepted=sum(m is not None for r,m in selected),
                good=sum(r["available"].get(m,False) for r,m in selected),
                wrong=sum(m is not None and not r["available"][m] for r,m in selected),
                missed=sum(m is None and any(r["available"].values()) for r,m in selected),
                protected_late=sum(36-r["metrics"][m]["protected"] for r,m in selected if m))


def judge(hosts):
    rows = [r for group in hosts.values() for r in group]
    scores = {m:grade(rows,m) for m in METHODS}
    a,b = (scores[m] for m in METHODS)
    improve = b["good"]>0 and b["wrong"]==0 and (a["wrong"]>0 or b["good"]>a["good"])
    for group in hosts.values():
        x,y = (grade(group,m) for m in METHODS)
        improve &= y["good"]>=x["good"] and y["missed"]<=x["missed"]
    eligible = sum(r["available"]["table"] for r in rows)
    return dict(hosts=hosts,scores=scores,eligible=eligible,
                engine="repeat" if eligible==len(rows) else "leave-unchanged",
                method="repeat-reserve" if improve else "keep-plain",release=False)


def review(early,later,rev,key):
    require(set(early)==set(later)==set(LABELS) and len({d["host"] for d in later.values()})==4
            and len({d["seed"] for d in later.values()})==4,"incomplete or reused holdout")
    decision = order()
    return judge({g:assess(early[g],later[g],g,rev,key,decision) for g in LABELS})


if __name__=="__main__":
    def read(stage):
        return {g:json.loads(Path(stage+"-"+g+".json").read_bytes()) for g in LABELS}
    result = review(read("before"),read("future"),*sys.argv[1:])
    print(json.dumps({k:v for k,v in result.items() if k!="hosts"}))
    Path("attention-review.json").write_text(json.dumps(result,sort_keys=True))
