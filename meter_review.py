"""Rebuild the clocks of both tenants. An experiment can be valid with a failed service gate."""
import json
from pathlib import Path
import sys

from alarm_review import require,same
from inflight_review import audit

SEQUENCES = {"A":("shared","separate"),"B":("separate","shared")}


SLICES = {"A":("shared","sliced"),"B":("sliced","shared")}


def positive(*values):
    return all(type(v) is int and v>0 for v in values)


def ordered(*times):
    return positive(*times) and all(a<b for a,b in zip(times,times[1:]))


def ordinary_cohort(data):
    """Fixed one-second cohort, starting at the first scheduled request after arrival."""
    arrival = data["inflight"]["arrival"]
    cohort = [a for a in data["api"] if a[2]>=arrival][:20]
    require(len(cohort)==20,"short ordinary stream")
    return cohort


def check_slices(meter,busy,locked,lookup,received):
    w = meter["writer"]
    chunks = w["chunks"]
    require(len(chunks)==8 and w["start"]==chunks[0]["start"] and
            w["ending"]==chunks[-1]["ending"] and w["committed"]==chunks[-1]["committed"],
            "missing staging receipts")
    last = 0
    for i,c in enumerate(chunks):
        require(same(c["index"],i) and same(c["visible"],32 if i==7 else 0) and
                ordered(c["start"],c["ending"],c["committed"]) and last<c["start"] and
                c["ending"]-c["start"]>=37_500_000,"partial charge or missing work")
        last = c["committed"]
    require(ordered(busy,chunks[0]["ending"],locked,lookup,meter["ack"],received)
            and ordered(chunks[0]["committed"],w["until"],chunks[1]["start"]),
            "receipt did not compete with first write")
    if w["resumed"] is True:
        require(meter["ack"]<w["until"],"priority released before confirmation")
    else:
        require(w["resumed"] is False and w["until"]-chunks[0]["committed"]>=150_000_000,
                "missing priority timeout")


def inspect_order(data,sha,run,layout):
    require(layout in ("shared","separate","sliced") and run.endswith("-"+layout),"unbound layout")
    report = audit(data,sha,run,"parallel",meter_trial=True)
    meter = data["meter_overlap"]
    shared = layout=="shared"
    probe = data["probes"][1]
    alarm = data["alarms"][1]
    row = data["inflight"]
    actor = data["owners"][0]
    require(meter["scope"]==data["dispatch"]["scope"] and meter["layout"]==layout
            and meter["pid"]==actor and meter["nonce"]==probe["nonce"],"unrelated order")
    x,y = meter["files"]
    require(len(x)==len(y)==2 and positive(*x,*y) and x[0]==y[0] and (x==y)==(layout!="separate"),
            "unexpected filesystem or file alias")
    w = meter["writer"]
    require(same(meter["rows"],[["red","batch-2",run,i,i+1] for i in range(32)]) and
            same(w["replay"],0),"other tenant missing or duplicate")
    (nonce,pid,attempt,busy,locked), = meter["finish"]
    require(pid==data["dispatch"]["exits"][0][0] and nonce==meter["nonce"],"wrong finish")
    events = data["dispatch"]["events"]
    finish,lookup = [next(e["at"] for e in events if e["phase"]=="other_free" and
                         e["op"]==op) for op in ("finish","lookup")]
    before,after = meter["before"],meter["after"]
    require(ordered(probe["checked"],before["start"],before["end"],after["start"],
                    after["end"],alarm[4],w["start"],meter["ready"],attempt,locked,
                    finish,lookup,alarm[5]),"wrong receipt order")
    require(ordered(attempt,w["ending"],w["committed"],data["stop_ns"]) and
            w["ending"]-w["start"]>=300_000_000,"missing slow write")
    if layout=="sliced":
        require(ordered(attempt,busy,locked),"slices did not contend")
        check_slices(meter,busy,locked,lookup,alarm[5])
    elif shared:
        require(ordered(attempt,busy,w["ending"],locked),"unproven write contention")
    else:
        require(busy is None and locked<w["ending"],"unproven isolation")
    cpu = after["cpu"]-before["cpu"]
    elapsed = after["end"]-before["start"]
    require(positive(before["tid"],before["cpu"],after["cpu"],cpu) and
            before["tid"]==after["tid"] and cpu<=elapsed+100_000,"thread accounting")
    sched = None
    if before["sched"] is not None or after["sched"] is not None:
        a,b = before["sched"],after["sched"]
        require(type(a)==type(b)==list and len(a)==len(b)==3 and
                all(type(x) is int and type(y) is int and 0<=x<=y for x,y in zip(a,b)),
                "scheduler counters")
        sched = [y-x for x,y in zip(a,b)]
    times = [row["arrival"],data["primary_checks"][1]["due"],probe["due"],probe["checked"],
             before["start"],after["end"],alarm[4],attempt,locked,finish,lookup,alarm[5]]
    pieces = ("queue","monitor","grant","claim_reply","model","pack","injection","write_wait",
              "finish","restart","reply")
    parts = dict(zip(pieces,[y-x for x,y in zip(times,times[1:])]))
    require(ordered(*times) and sum(parts.values())==report["alarm_ns"][1],"incomplete latency")
    cohort = ordinary_cohort(data)
    return dict(layout=layout,parts_ns=parts,thread_cpu_ns=cpu,sched_delta=sched,
                model_envelope_ns=elapsed,alarm_ns=report["alarm_ns"],late=report["late"],
                ordinary_ns=[a[6]-a[2] for a in cohort],usage=sum(i[-1] for i in meter["rows"]),
                billing=report["billing"],units=report["training_units"],
                meter_ns=w["committed"]-alarm[4],priority_timeout=w.get("resumed") is False,release=False)


def compare(orders,sha,key,*,sliced=False):
    sequences = SLICES if sliced else SEQUENCES
    candidate = "sliced" if sliced else "separate"
    results = {}
    hosts = set()
    require(set(orders)==set(sequences),"missing order pair")
    for group,sequence in sequences.items():
        trials = orders[group]
        require(set(trials)==set(sequence),"incomplete layouts")
        left,right = (trials[x] for x in sequence)
        if sliced:
            for d in (left,right):
                pause = d["interruption"]
                require(pause["restart"]["start"]-pause["fault"]["end"]>=3_250_000_000,
                        "missing extended monitoring fault")
        host = left["state_audit"]["machine"]
        require(same(host,right["state_audit"]["machine"]) and host["boot"] not in hosts and
                left["stop_ns"]<right["window"][0],"different host or wrong order")
        hosts.add(host["boot"])
        results[group] = {layout:inspect_order(trials[layout],sha,key+"-"+group+"-"+layout,layout)
                          for layout in sequence}
    passed = all(r["shared"]["late"]==2 and r[candidate]["late"]==0 and
                 r[candidate]["alarm_ns"][1]<r["shared"]["alarm_ns"][1] and
                 max(r[candidate]["ordinary_ns"])<=max(r["shared"]["ordinary_ns"])
                 and (not sliced or (r[candidate]["meter_ns"]<=500_000_000 and
                                     not r[candidate]["priority_timeout"]))
                 for r in results.values())
    return dict(results=results,paired_gate=passed,release=False)


if __name__=="__main__":
    path,sha,key,mode = sys.argv[1:]
    if mode in ("compare","slices"):
        sequences = SLICES if mode=="slices" else SEQUENCES
        orders = {g:{m:json.loads((Path(path)/("meter-"+g)/(m+".json")).read_bytes())
                     for m in seq} for g,seq in sequences.items()}
        print(json.dumps(compare(orders,sha,key,sliced=mode=="slices"),sort_keys=True))
    else:
        print(json.dumps(inspect_order(json.loads(Path(path).read_bytes()),sha,key,mode),sort_keys=True))
