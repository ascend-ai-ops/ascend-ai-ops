"""Rebuild two independent learners and both service placements from raw clocks."""
import json
from pathlib import Path
import sys

from alarm_review import require,same
from attention_evidence import PIN
from attention_plan import TTL_NS
from attention_review import audit_stage
from clock_review import END,DEADLINE
from cotenant_plan import METHODS,POOLS,layout,origin,partition
from cut_review import fingerprint
from forecast_review import CONTRACT
from holdout_review import training_updates
from learning_draw import LABELS
from proposal_replay import order
from rollback_cross import ARMS


def prior_window(w,new,mask,after,closed):
    tr = w["training"]
    updates = training_updates(w)
    ident = tr["train_mask"]
    require(w["initial"]==new["initial"] and w["start"]==new["start"]
            and after<w["ready"]<w["received"]<w["start"]
            and w["start"]+updates[-1][1]<=w["finish"]<closed,"unpaired training window")
    require(ident["mask"]==mask and ident["nice"]==0 and tr["final_eval"]["exact_matches"]==32
            and updates[0][0]<END//10 and type(tr["trainer_cpu_ns"])==int,"resident placement or quality")
    # The same kernels run independently in two containers, so PIDs may coincide.
    mixed = new["training"]["updates"]
    require(mixed[0][0]<END//10 and max(mixed[0][0],updates[0][0])<min(mixed[-1][1],updates[-1][1]),
            "non-overlapping training")
    return sum(b<=END for _,b in updates)


def audit(d,label,rev,key,held,decision):
    masks = d["masks"]
    ids = sorted(masks["shared"]+masks["apart"])
    require(same(masks,partition(ids)) and set(d["pools"])==set(POOLS)
            and set(d["topology"]["siblings"])==set(map(str,ids)),"partition")
    groups,scopes = {},{}
    prev = d["sampled_ns"]
    for pool in layout(label,held):
        trials = d["pools"][pool]
        group,scope = audit_stage(dict(d,trials=trials),label,rev,key,held,decision)
        require(scope["mask"]==masks[pool],"wrong pool")
        scopes[pool] = scope
        for t in trials:
            guest,other = t["receipt"],t["resident"]
            mode = guest["compile"]["variant"]
            pair = fingerprint([key,label,d["seed"],pool,mode])
            require(prev<t["opened"]<t["start"]<t["stop"]<t["closed"]
                    and t["pair"]==pair==other["key"] and other["commit"]==rev
                    and other["cpus"]==masks["shared"] and other["quota"]=="10000 10000"
                    and 0<other["peak"]<=other["limit"]==4*2**30 and len(other["runs"])==4,
                    "wrong reservation or pair")
            last = t["opened"]
            for w,new in zip(other["runs"],guest["runs"]):
                r = group[mode][new["arm"]]
                r["resident"] = prior_window(w,new,masks["shared"],last,t["closed"])
                last = w["finish"]
            prev = t["closed"]
        groups[pool] = group
    require(same(dict(scopes["shared"],mask=[]),dict(scopes["apart"],mask=[])),"different pool models")
    return groups,scopes


def qualify(groups,arm):
    # Audit the hard conditions independently of the online selector.
    results = {}
    for pool in POOLS:
        base = groups[pool]["last"][arm]
        for mode in ("last","table"):
            r = groups[pool][mode][arm]
            ref = groups["apart"][mode][arm]["resident"]
            veto = []
            if r["steps"]<CONTRACT["minimum_steps"]:
                veto.append("training")
            if r["timely"]<180 or r["p95_ns"]>DEADLINE:
                veto.append("service")
            if mode=="table":
                if (10*r["steps"]<9*base["steps"] or 10*r["cpu_ns"]>9*base["cpu_ns"]
                        or any(10*r[k]>11*base[k] for k in ("elapsed","peak"))
                        or not set(base["protected"])<=set(r["protected"])
                        or any(u>v for u,v in zip(base["tenants"],r["tenants"]))):
                    veto.append("engine")
            if r["resident"]<60 or 10*r["resident"]<9*ref:
                veto.append("resident")
            results[pool+"/"+mode] = dict(veto=veto,steps=r["steps"],resident=r["resident"],reference=ref,
                                         late=180-r["timely"],protected_late=36-len(r["protected"]),
                                         duration=r["duration_ns"])
    return results


def rerank(rows,home):
    ranked = sorted((x["duration"],k) for k,x in rows.items() if not x["veto"])
    best = ranked[0][1] if ranked else None
    local = next((k for _,k in ranked if k.startswith(home+"/")),None)
    return dict(home=local,overflow=local or best,joint=best)


def inspect(ticket,d,label,rev,key,decision):
    earlier = ticket["early"]
    pre,pools = audit(earlier,label,rev,key,False,decision)
    expected = {arm:rerank(qualify(pre,arm),origin(label)) for arm in ARMS}
    require(ticket["parent"]==PIN and ticket["source"]==fingerprint(earlier)
            and same(ticket["proposal"],expected) and ticket["release"] is False
            and d["sealed"]==fingerprint(ticket),"unsealed choice")
    post,active = audit(d,label,rev,key,True,decision)
    ends = [t["closed"] for trials in earlier["pools"].values() for t in trials]
    stop = max(t["closed"] for trials in d["pools"].values() for t in trials)
    require(same(pools,active) and max(ends)<ticket["issued_ns"]<d["sampled_ns"]
            and stop-min(ends)<TTL_NS,"stale or changed allocation")
    return [dict(home=origin(label),arm=arm,predicted=expected[arm],actual=qualify(post,arm)) for arm in ARMS]


def score(rows,method):
    n = dict(accepted=0,good=0,wrong=0,missed=0,moves=0,saved=0,harmed=0,resident=0,late=0,protected_late=0)
    for r in rows:
        chosen = r["predicted"][method]
        local = r["predicted"]["home"]
        actual = r["actual"]
        local_ok = bool(local and not actual[local]["veto"])
        if chosen is None:
            n["missed"] += any(not v["veto"] for v in actual.values())
            n["harmed"] += local_ok
            continue
        v = actual[chosen]
        ok = not v["veto"]
        n["accepted"] += 1
        n["moves"] += not chosen.startswith(r["home"]+"/")
        n["good"] += ok
        n["wrong"] += not ok
        n["saved"] += ok and not local_ok
        n["harmed"] += not ok and local_ok
        n["resident"] += "resident" in v["veto"]
        for k in ("late","protected_late"):
            n[k] += v[k]
    return n


def review(early,later,rev,key):
    require(set(early)==set(later)==set(LABELS) and len({d["host"] for d in later.values()})==4
            and len({d["seed"] for d in later.values()})==4,"holdout scope")
    decision = order()
    hosts = {g:inspect(early[g],later[g],g,rev,key,decision) for g in LABELS}
    rows = [r for group in hosts.values() for r in group]
    scores = {m:score(rows,m) for m in METHODS}
    repeat = [m for m,v in scores.items() if m!="home" and v["saved"] and not v["wrong"]
              and not v["resident"] and not v["harmed"] and v["missed"]<=scores["home"]["missed"]
              and sum(score(group,m)["saved"]>0 for group in hosts.values())>=2]
    return dict(hosts=hosts,scores=scores,repeat=repeat,release=False)


if __name__=="__main__":
    def read(stage):
        return {g:json.loads(Path(stage+"-"+g+".json").read_bytes()) for g in LABELS}
    result = review(read("before"),read("future"),*sys.argv[1:])
    print(json.dumps(result["scores"]),result["repeat"])
    Path("cotenant-review.json").write_text(json.dumps(result,sort_keys=True))
