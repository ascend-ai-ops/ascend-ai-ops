"""Replay both solo controls, per-batch delivery clocks and sealed location choices."""
import json
from pathlib import Path
import sys

from alarm_review import require,same
from attention_plan import TTL_NS
from bracket_plan import CALIBRATION,METHODS,BLOCKS,layout,sequence
from clock_review import DEADLINE,END
from cut_review import fingerprint
from delivery_slack import window_order,margins
from dispatch_restore import simultaneous
from proposal_replay import order
from rollback_cross import ARMS
from topology_evidence import PIN
from topology_review import LABELS,POOLS,RAY,expected,verify_sample


def remaining(w,items,decision):
    ordered = window_order(w,items,decision)
    records = w["records"]
    result = margins(ordered,records)
    first = {k:t for t,k,_,retry in ordered if not retry}
    burst = [min(first[k]+DEADLINE,END)-record[2]
             for (_,k,_,retry),record in zip(ordered,records) if retry]
    require(len(burst)==60 and len(first)==180 and min(burst)>=result["all_ns"],"wrong burst")
    return dict(result,burst_ns=min(burst))


def audit(d,block,rev,key,future,decision):
    seed = d["seed"]
    pools = sequence(block,future)
    l = layout(block)
    require(d["block"]==block and d["layout"]==l and d["rev"]==rev and d["key"]==key
            and d["ray"]==RAY and len(d["host"])==64 and len(d["samples"])==len(pools)
            and same(d["masks"],expected(d["topology"])) and type(seed)==int
            and 0<=seed<2**52 and (seed!=CALIBRATION)==future,"unexpected allocation")
    prev = d["sampled_ns"]
    identities,graphs = set(),set()
    rows = {a:{p:[] for p in ("solo",*POOLS)} for a in ARMS}
    items = simultaneous(seed)
    for i,(p,t) in enumerate(zip(pools,d["samples"])):
        pair = fingerprint([rev,key,block,seed,l,p,i])
        values = {a:{} for a in ARMS}
        verify_sample(d,t,l,p,pair,prev,decision,values,identities,graphs)
        if p!="solo":
            for w in t["receipt"]["runs"]:
                r = values[w["arm"]][p]
                r.update(remaining(w,items,decision))
                require((r["all_ns"]<0)==bool(r["late"]) and
                        (r["protected_ns"]<0)==bool(r["protected_late"]),"inconsistent delivery")
        for a in ARMS:
            rows[a][p].append(values[a][p])
        prev = t["closed"]
    require(len(graphs)==len(identities)==1,"model changed")
    return rows,(d["host"],d["topology"],graphs.pop(),identities.pop())


def covered(v,ref):
    return v["resident"]>=max(60,(9*ref+9)//10)


def independently(r):
    out = dict.fromkeys(METHODS)
    ref = max(r["solo"])
    if 100*min(r["solo"])<90*ref:
        return out
    for m in METHODS:
        scores = []
        for p in POOLS:
            a,b = r[p]
            must_pass = [b] if m=="latest" else [a,b]
            if any(not x["viable"] or not covered(x,ref) for x in must_pass):
                continue
            slack = min(a["burst_ns"],b["burst_ns"]) if m=="reserve" else b["burst_ns"]
            scores.append((-slack,p))
        if scores:
            out[m] = min(scores)[1]
    return out


def inspect(ticket,future,block,rev,key,decision):
    d = ticket["early"]
    pre,scope = audit(d,block,rev,key,False,decision)
    forecasts = {a:independently(pre[a]) for a in ARMS}
    require(ticket["parent"]==PIN and ticket["source"]==fingerprint(d) and ticket["release"] is False
            and same(forecasts,ticket["choices"]) and future["sealed"]==fingerprint(ticket),"unsealed forecasts")
    post,active = audit(future,block,rev,key,True,decision)
    require(scope==active and d["samples"][-1]["closed"]<ticket["issued_ns"]<future["sampled_ns"],
            "changed site or invalid clock")
    age = future["samples"][-1]["closed"]-d["samples"][0]["closed"]
    budget = sum(t["closed"]-t["opened"] for t in d["samples"])
    return dict(layout=layout(block),fresh=age<TTL_NS,age_ns=age,budget_ns=budget,pre=pre,post=post,
                choices=forecasts),scope


def outcomes(h,arm):
    post = h["post"][arm]
    reference = max(post["solo"])
    return {p:dict(row=post[p][0],covered=covered(post[p][0],reference),
                   met=covered(post[p][0],reference) and post[p][0]["viable"]) for p in POOLS}


def score(blocks,method):
    result = dict(accepted=0,good=0,wrong=0,missed=0,feasible=0,resident=0,late=0,protected_late=0,
                  repeat_veto=0,changed=0,saved=0,lost=0,unstable=0,stale=0)
    for h in blocks.values():
        for arm in ARMS:
            a,b = sorted(h["pre"][arm]["solo"])
            result["unstable"] += 10*a<9*b
            result["stale"] += not h["fresh"]
            actual = outcomes(h,arm)
            possible = any(v["met"] for v in actual.values())
            result["feasible"] += possible
            choice = h["choices"][arm]
            picked = choice[method] if h["fresh"] else None
            latest = choice["latest"] if h["fresh"] else None
            latest_ok = latest is not None and actual[latest]["met"]
            if picked is None:
                result["missed"] += possible
                result["repeat_veto"] += latest is not None
                result["lost"] += latest_ok
                continue
            v = actual[picked]
            result["changed"] += picked!=latest
            result["accepted"] += 1
            result["good"] += v["met"]
            result["wrong"] += not v["met"]
            result["saved"] += v["met"] and not latest_ok
            result["lost"] += latest_ok and not v["met"]
            result["resident"] += not v["covered"]
            for field in ("late","protected_late"):
                result[field] += v["row"][field]
    return result


def review(early,later,rev,key):
    require(set(early)==set(later)==set(BLOCKS) and len({d["seed"] for d in later.values()})==8
            and len({d["host"] for d in later.values()})==4,"holdout scope")
    decision = order()
    blocks,hosts = {},{}
    for b in BLOCKS:
        h,scope = inspect(early[b],later[b],b,rev,key,decision)
        require(hosts.setdefault(b[0],scope)==scope,"host changed between layouts")
        if b.endswith("2"):
            require(later[b[0]+"1"]["samples"][-1]["closed"]<early[b]["early"]["sampled_ns"],
                    "overlapping blocks")
        blocks[b] = h
    scores = {m:score(blocks,m) for m in METHODS}
    # A clean but empty recommendation cannot be promoted.
    base = scores["latest"]
    repeat = []
    for m in METHODS[1:]:
        s = scores[m]
        sites = sum(score({b:blocks[b] for b in BLOCKS if b.startswith(g)},m)["good"]>0 for g in LABELS)
        if (not s["wrong"] and not s["lost"] and not s["stale"] and sites>=2
                and s["good"]>=base["good"] and (s["saved"] or base["wrong"])):
            repeat.append(m)
    return dict(blocks=blocks,scores=scores,repeat=repeat,release=False)


if __name__=="__main__":
    def read(stage):
        return {b:json.loads(Path(stage+"-"+b+".json").read_bytes()) for b in BLOCKS}
    result = review(read("before"),read("future"),*sys.argv[1:])
    print(json.dumps(result["scores"]),result["repeat"])
    Path("bracket-review.json").write_text(json.dumps(result,sort_keys=True))
