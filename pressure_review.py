"""Reconstruct queue snapshots from receipt intervals, independent of dispatch decisions."""
from collections import Counter
from delivery_pressure import ARMS,SITES,SIZE,THRESHOLD
from slot_protocol import MS,SLO,sha
from slot_review import need


def verify_pressure(case,row):
    events = row["events"]
    queued = [e for e in events if e.get("answer") is not None]
    need(events[case["at"]] in queued and events[16] in queued,"missing comparison")
    hits = {case["at"]:case["ms"]}
    if case.get("second_ms"):
        hits[case["at"]+1] = case["second_ms"]
        need(events[case["at"]+1] in queued,"missing second intervention")
    need(all(("flush" in e)==(e["index"] in hits and case["site"]=="flush") and
             ("transport" in e)==(e["index"]==case["at"] and case["site"]=="transport")
             for e in events),"wrong intervention")
    costs = Counter()
    lanes = {}
    last = {}
    clocks = set()
    for e in sorted(queued,key=lambda item:item["enqueued"]):
        i = e["index"]
        at,start,release = e["enqueued"],e["started"],e["released"]
        need(e["returned"]<=at<=start<=e["writing"]<=e["finished"]<=release<=row["finish"]
             and at not in clocks and release not in clocks and at<release,"pressure clocks")
        clocks.update((at,release))
        active = [other["enqueued"] for other in queued if other["lane"]=="normal"
                  and other["enqueued"]<at<other["released"]]
        age = at-min(active,default=at)
        separate = i%16==0 and (case["mode"]=="dedicated" or
                                case["mode"]=="adaptive" and age>=THRESHOLD)
        if case["mode"] in ("borrow","guarded"):
            occupied = any(o["lane"]=="priority" and o["enqueued"]<at<o["released"] for o in queued)
            next_index = i+16-i%16
            protected = case["mode"]=="guarded" and row["begin"]+next_index*10*MS<=at+SLO["priority_ms"]*MS
            separate = age>=THRESHOLD and (i%16==0 or (not occupied and not protected))
            costs["deferred_for_priority"] += int(i%16!=0 and age>=THRESHOLD and not occupied and protected)
            costs["borrowed"] += int(separate and i%16!=0)
        lane = "priority" if separate else "normal"
        need(e["age"]==age and e["lane"]==lane,"queue snapshot or decision")
        need(lanes.setdefault(lane,e["writer_id"])==e["writer_id"] and
             start>=last.get(lane,0),"concurrent lane")
        last[lane] = release
        costs["diverted"] += int(separate)
        if i==16:
            costs["queue16_ns"] += start-at
            costs["diverted16"] += int(separate)
            costs["writer_busy16"] += int(age>=THRESHOLD)
        if i not in hits:
            continue
        costs["probes" if i==case["at"] else "second_holds"] += 1
        delay = hits[i]*MS
        if case["site"]=="writer":
            need(e["writing"]-start>=delay,"writer hold")
        if case["site"]=="flush":
            a,b,c,d,f,n,dev,body = e["flush"]
            need(start<=a<=b<=c<=d<=f<=e["writing"] and c-b>=delay
                 and n==SIZE and type(dev)==int and body==sha(e["answer"][-1]),"file barrier")
            costs["fsync_ns"] += d-c
        if case["site"]=="transport":
            a,b,c,d,body = e["transport"]
            need(e["returned"]<=a<=b<=c<=d<=at and c-b>=delay
                 and body==sha(e["answer"][-1]),"transfer barrier")
            costs["roundtrip_ns"] += d-a
    if "stratum" in case:
        for role in (True,False):
            previous = 0
            for e in sorted((e for e in queued if (e["index"]%16==0)==role),key=lambda e:e["writing"]):
                need(previous<=e["writing"],"concurrent ledger mutation")
                previous = e["accounted"]
    need(len(lanes)==len(set(lanes.values())),"not independent")
    return costs


def decisions(groups):
    out = {}
    for site in SITES:
        totals = {}
        cases = {}
        for policy in ARMS:
            rows = {k.rsplit("/",1)[0]:v for k,v in groups.items()
                    if k.startswith(site+"/") and k.endswith("/"+policy)}
            need(len(rows)==6 and all(v["windows"]==v["probes"]==2 for v in rows.values()),"incomplete block")
            cases[policy] = rows
            t = Counter()
            for row in rows.values():
                t.update(row)
            t["timely"] = t["accept"]-t["late"]
            totals[policy] = t
        reasons = []
        auto = totals["adaptive"]
        if auto["posting_crossed"] or auto["posted_priority_late"]:
            reasons.append("late accounting")
        if auto["priority_missed"] or auto["train_late"]:
            reasons.append("service floor")
        for policy in ("shared","dedicated"):
            for key,counts in cases["adaptive"].items():
                for name in ("train_late","priority_missed","ordinary_missed"):
                    if counts[name]>cases[policy][key][name]:
                        reasons.append("/".join((policy,key,name)))
        if auto["timely"]<=totals["shared"]["timely"]:
            reasons.append("no gain over shared")
        if auto["timely"]<totals["dedicated"]["timely"]:
            reasons.append("below dedicated")
        if not 0<auto["diverted"]<totals["dedicated"]["diverted"]:
            reasons.append("no selective exposure")
        out[site] = dict(results=totals,reasons=reasons,status="reject" if reasons else "review",
                         restore="shared",release=False)
    return out


def verify_manifests(bound,work,billed,pending,manifests,policies=ARMS):
    def mode(key):
        return work[int(key.split("/")[0])-1]["mode"]
    expected = {}
    for policy in policies:
        accepted = sorted(row for row in billed if mode(row[0])==policy)
        waiting = sorted(k for k in pending if mode(k)==policy)
        all_keys = sorted(waiting+[row[0] for row in accepted])
        identity = sha([bound,policy,all_keys])
        expected[policy] = sha(dict(accepted=accepted,unconfirmed=[],pending=waiting,
                                   partitions=[sha([identity,i]) for i in (0,1)],release=False))
    need(manifests==expected,"partition manifest")


def accounting(row,case=None):
    costs = Counter()
    for e in row["events"]:
        if e.get("answer") is None:
            need("accounted" not in e,"unearned receipt")
            continue
        posted = e["accounted"]
        need(e["finished"]<=posted<=e["released"],"confirmation clock")
        if e["state"]=="accept":
            i = e["index"]
            due = row["begin"]+(case["arrivals"][i] if case else 10*MS*i)
            priority = i in case["priority"] if case else i%16==0
            costs["proof_ns"] += posted-e["finished"]
            costs["posted_late"] += int(posted>due+25*MS)
            costs["posting_crossed"] += int(e["limit"] is not None and posted>=e["limit"])
            costs["posted_priority_late"] += int(priority and posted>due+100*MS)
    return costs
