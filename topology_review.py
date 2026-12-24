"""Check guest-visible topology and compare the reservation reference with solo windows."""
import json
from pathlib import Path
import re
import sys

from alarm_review import require,same
from attention_plan import SEED,TTL_NS
from clock_review import END
from cotenant_evidence import PIN
from cotenant_review import prior_window
from cut_review import fingerprint
from forecast_review import fits
from holdout_review import training_updates
from learning_draw import LABELS
from learning_review import measurements
from proposal_replay import order
from quota_cadence import plan
from rollback_cross import ARMS

RAY = "b03b26af4bcfdb02ccf431b1e0574b4e1805fc9a"
LAYOUTS = ("compact","striped")
POOLS = ("shared","apart")
METHODS = ("apart","solo")


def expected(device):
    # Independent of the planner. Only accept two complete sibling pairs.
    siblings = device["siblings"]
    ids = sorted(map(int,siblings))
    require(device["threads"]==len(ids)==4 and device["cores"]==2 and device["model"]
            and len(set(ids))==4,"no topology contrast")
    pairs = set()
    for cpu in ids:
        match = re.fullmatch(r"([0-9]+)([-,])([0-9]+)",siblings[str(cpu)])
        require(match,"unsupported sibling list")
        first,sep,second = match.groups()
        a,b = sorted([int(first),int(second)])
        require(a!=b and (sep=="," or int(second)==int(first)+1) and cpu in (a,b),"invalid sibling pair")
        pairs.add((a,b))
    require(len(pairs)==2 and sorted(x for pair in pairs for x in pair)==ids,"incomplete sibling pair")
    compact = sorted(pairs)[0]
    striped = sorted(min(pair) for pair in pairs)
    return {k:dict(shared=list(v),apart=sorted(set(ids)-set(v))) for k,v in zip(LAYOUTS,[compact,striped])}


def sequence(label,held):
    layouts = LAYOUTS[::-1] if label in "CD" else LAYOUTS
    pools = ("shared","solo","apart") if label in "AC" else ("apart","solo","shared")
    seq = [(l,p) for l in layouts for p in pools]
    return seq[::-1] if held else seq


def solo_steps(w,mask,after,closed):
    updates = training_updates(w)
    tr = w["training"]
    ident = tr["train_mask"]
    require(ident["mask"]==mask and ident["nice"]==0 and tr["final_eval"]["exact_matches"]==32
            and after<w["ready"]<w["received"]<w["start"] and updates[0][0]<END//10
            and w["start"]+updates[-1][1]<=w["finish"]<closed,"invalid solo window")
    return sum(b<=END for a,b in updates)


def verify_sample(d,t,layout,pool,pair,prev,decision,observations,identities,graphs):
    rev,seed,masks = d["rev"],d["seed"],d["masks"]
    mask = masks[layout]["shared"]
    other = t["resident"]
    require(0<prev<t["opened"]<t["closed"] and t["pair"]==pair==other["key"]
            and other["commit"]==rev and same(other["cpus"],mask) and other["quota"]=="10000 10000"
            and 0<other["peak"]<=other["limit"]==4*2**30 and len(other["runs"])==4,"wrong reservation")
    last = t["opened"]
    if pool=="solo":
        require(set(t)=={"opened","closed","pair","resident"},"extra workload in control")
    else:
        r = t["receipt"]
        c = r["compile"]
        require(t["opened"]<t["start"]<t["stop"]<t["closed"] and same(r["cpus"],masks[layout][pool])
                and c["variant"]=="table" and len(c["graph"])==len(c["source"])==64
                and c["graph_bytes"]>c["buffers"]==259760 and min(c["prepare_ns"],c["export_ns"])>0
                and c["prepare_ns"]+c["export_ns"]<r["end"]-r["begin"],"guest engine or placement")
        vals = measurements(dict(d,trials=[t]),["free"],decision,decoder="table")
        graphs.add((c["source"],c["graph"],c["graph_bytes"],r["runs"][0]["checkpoint"]))
    for i,(arm,w) in enumerate(zip(plan(seed,0),other["runs"])):
        identities.add(w["initial"])
        row = observations[arm]
        if pool=="solo":
            row[pool] = solo_steps(w,mask,last,t["closed"])
        else:
            steps = prior_window(w,r["runs"][i],mask,last,t["closed"])
            v = vals[arm]["free"][0]
            row[pool] = dict(resident=steps,guest=v["steps"],viable=fits(v),
                             late=180-v["timely"],protected_late=36-len(v["protected"]))
        last = w["finish"]


def audit(d,label,rev,key,held,decision):
    seed = d["seed"]
    masks = expected(d["topology"])
    require(d["label"]==label and d["rev"]==rev and d["key"]==key and d["ray"]==RAY
            and type(seed)==int and 0<=seed<2**52 and (seed!=SEED)==held and len(d["host"])==64
            and same(masks,d["masks"]) and len(d["samples"])==6,"experiment scope")
    prev = d["sampled_ns"]
    identities,graphs = set(),set()
    observations = {l:{a:{} for a in ARMS} for l in LAYOUTS}
    for (layout,pool),t in zip(sequence(label,held),d["samples"]):
        pair = fingerprint([key,label,seed,layout,pool])
        verify_sample(d,t,layout,pool,pair,prev,decision,observations[layout],identities,graphs)
        prev = t["closed"]
    require(len(identities)==len(graphs)==1,"different model")
    return observations,(d["host"],d["topology"],graphs.pop(),identities.pop())


def cleared(row,pool,reference):
    n = row[pool]["resident"]
    ref = row["solo"] if reference=="solo" else row["apart"]["resident"]
    return n>=60 and 10*n>=9*ref


def predict(obs):
    return {l:{arm:{p:{m:r[p]["viable"] and cleared(r,p,m) for m in METHODS}
                    for p in POOLS} for arm,r in group.items()} for l,group in obs.items()}


def inspect(ticket,d,label,rev,key,decision):
    earlier = ticket["early"]
    pre,scope = audit(earlier,label,rev,key,False,decision)
    predictions = predict(pre)
    require(ticket["parent"]==PIN and ticket["source"]==fingerprint(earlier)
            and same(ticket["proposal"],predictions) and ticket["release"] is False
            and d["sealed"]==fingerprint(ticket),"prediction changed")
    post,active = audit(d,label,rev,key,True,decision)
    require(scope==active and earlier["samples"][-1]["closed"]<ticket["issued_ns"]<d["sampled_ns"],
            "changed site or time")
    age = d["samples"][-1]["closed"]-earlier["samples"][0]["closed"]
    return dict(age_ns=age,fresh=age<TTL_NS,actual=post,predicted=predictions)


def score(hosts):
    scores = {m:dict(accepted=0,good=0,wrong=0,missed=0,resident=0,late=0,protected_late=0) for m in METHODS}
    for h in hosts.values():
        for l,group in h["actual"].items():
            for arm,r in group.items():
                for p in POOLS:
                    ok = cleared(r,p,"solo")
                    valid = ok and r[p]["viable"]
                    for m,s in scores.items():
                        if not h["fresh"] or not h["predicted"][l][arm][p][m]:
                            s["missed"] += valid
                            continue
                        s["accepted"] += 1
                        s["good"] += valid
                        s["wrong"] += not valid
                        s["resident"] += not ok
                        for k in ("late","protected_late"):
                            s[k] += r[p][k]
    return scores


def review(early,later,rev,key):
    require(set(early)==set(later)==set(LABELS) and len({d["host"] for d in later.values()})==4
            and len({d["seed"] for d in later.values()})==4,"incomplete holdout")
    decision = order()
    hosts = {g:inspect(early[g],later[g],g,rev,key,decision) for g in LABELS}
    return dict(hosts=hosts,scores=score(hosts),release=False)


if __name__=="__main__":
    def read(stage):
        return {g:json.loads(Path(stage+"-"+g+".json").read_bytes()) for g in LABELS}
    result = review(read("before"),read("future"),*sys.argv[1:])
    print(json.dumps(result["scores"]))
    Path("topology-review.json").write_text(json.dumps(result,sort_keys=True))
