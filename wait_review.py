"""Independent check of observed grant attempts and time spent in the other tenant's batch."""
import json
from pathlib import Path
import sys

from alarm_review import require,same
from takeover_review import inspect

SEQUENCES = {"A":("default","short"),"B":("short","default")}


def waits(events,clocks,mode):
    relevant = [e for e in events if e["op"] in ("claim","reserve")]
    require(len(relevant)==len(clocks) and mode in SEQUENCES["A"],"missing lock traces")
    result = []
    for e,row in zip(relevant,clocks):
        policy,nonce,op,at,start,end,retries = row
        require(same([policy,nonce,op,at],[mode,e["nonce"],e["op"],e["at"]]) and
                all(type(n)==int for n in (start,end,retries)) and e["seen"]<=start<=end<=at
                and retries>=0 and (mode=="short" or retries==0),"wrong policy, identity or clock")
        result.append(dict(phase=e["phase"],op=op,outcome=e["outcome"],lock_ns=end-start,
                           retries=retries,age_ns=at-e["seen"],pre_ns=start-e["seen"]))
    return result


def split(chunks,start):
    # Separate injected work from all time outside the chunk hold windows.
    hold = sum(c["ending"]-c["start"] for c in chunks)
    settle = sum(c["committed"]-c["ending"] for c in chunks)
    gaps = [b["start"]-a["committed"] for a,b in zip(chunks,chunks[1:])]
    entry = chunks[0]["start"]-start
    total = chunks[-1]["committed"]-start
    excess = hold-300_000_000
    require(len(chunks)==8 and min(entry,excess,settle,*gaps)>=0 and
            total==hold+settle+sum(gaps)+entry,"invalid batch decomposition")
    return dict(entry=entry,hold=hold,excess=excess,settle=settle,gaps=gaps,total=total)


def check(data,rev,key,group,mode):
    run = f"{key}-{mode}-{group}-bounded-warm-sliced"
    r = inspect(data,rev,run,"warm",bounded=True)
    meter = data["meter_overlap"]
    trace = waits(data["dispatch"]["events"],meter["waits"],mode)
    phases = {x["phase"]:x for x in trace if x["op"]=="reserve" and x["outcome"]=="reserved"}
    probe = phases["expired"]
    pieces = split(meter["writer"]["chunks"],data["alarms"][1][4])
    require(pieces["total"]==r["meter_ns"] and r["billed"]==528 and r["training"]==4,
            "wrong order or cost")
    return dict(negative=probe,protected=phases["other_free"],batch=pieces,alarm_ns=r["alarm_ns"],
                ordinary=r["ordinary_max_ns"],priority_timeout=r["priority_timeout"],
                late=r["late"],max_lock_ns=max(x["lock_ns"] for x in trace),
                retries=sum(x["retries"] for x in trace),effective=r["training"],billed=r["billed"])


def compare(orders,rev,key):
    hosts,volumes = set(),set()
    report,veto = {},[]
    require(set(orders)==set(SEQUENCES),"missing group")
    for group,sequence in SEQUENCES.items():
        rows = orders[group]
        require(set(rows)==set(sequence),"missing order")
        a,b = [rows[m] for m in sequence]
        machine = a["state_audit"]["machine"]
        require(same(machine,b["state_audit"]["machine"]) and machine["boot"] not in hosts and
                a["volume_check"]["at"]<b["window"][0],"incorrect sequence or host")
        hosts.add(machine["boot"])
        pair = report[group] = {}
        for mode in sequence:
            order = rows[mode]
            volumes.add(order["volume_check"]["authority"][0][1])
            r = pair[mode] = check(order,rev,key,group,mode)
            for target,passed in [("alarm",not r["late"] and not r["priority_timeout"]),
                                  ("ordinary",r["ordinary"]<=250_000_000),
                                  ("billing",r["batch"]["total"]<=500_000_000)]:
                if not passed:
                    veto.append([group,mode,target])
        if pair["short"]["negative"]["lock_ns"]>=pair["default"]["negative"]["lock_ns"]:
            veto.append([group,"short","no lock improvement"])
    require(len(volumes)==4,"reused volume")
    return dict(results=report,veto=veto,paired_gate=not veto,release=False)


if __name__=="__main__":
    path,rev,key = sys.argv[1:]
    orders = {g:{m:json.loads((Path(path)/("wait-"+g)/(m+".json")).read_bytes()) for m in seq}
              for g,seq in SEQUENCES.items()}
    result = compare(orders,rev,key)
    from wait_control import audit
    result["controls"] = {g:audit(json.loads((Path(path)/("wait-"+g)/"control.json").read_bytes()))
                          for g in SEQUENCES}
    print(json.dumps(result,sort_keys=True))
    Path("wait-review.json").write_text(json.dumps(result,sort_keys=True))
