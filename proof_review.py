"""Reconstruct service order, outstanding durable receipts and permission checks from timestamps."""
from collections import Counter
from delivery_pressure import SIZE
from proof_pipeline import ARMS,CAP,RESERVE
from slot_protocol import MS,sha
from slot_review import need


def audit(case,row):
    mode = case["mode"]
    events = row["events"]
    zero = row["begin"]
    end = row["finish"]
    fields = {"proof_started","proof_ready","witness_id","accounted"}
    active = []
    for e in events:
        if not e.get("answer"):
            need(not set(e)&(fields|{"pruned","enqueued","writing","admitted","flush","released"}),
                 "write without model result")
        else:
            active.append(e)
    counts = Counter()
    issued = []
    writer = witness = None
    last = previous_proof = zero
    high = 0
    for e in sorted(active,key=lambda item:item["enqueued"]):
        i = e["index"]
        start,gate,release = e["started"],e["admitted"],e["released"]
        need(e["returned"]<=e["collected"]<=e["enqueued"]<=start<=gate<=e["writing"]
             and e["finished"]<=release<=end and last<=start,"parallel or reversed delivery")
        need(e["dispatch"]<=e["rpc"]<=e["checked"] and e["rpc"]<e["submitted"]<=e["collected"],
             "submission clock")
        last = release
        if writer is None:
            writer = e["writer_id"]
        need(writer==e["writer_id"],"multiple writers")
        if mode in ("capped","pruned","fenced","reserve") and len(issued)>=CAP:
            need(gate>=issued[-CAP],"confirmation capacity exceeded")
        limit = e["limit"]
        expired = limit is not None and gate>=limit
        if limit is not None and (mode=="fenced" or mode=="reserve" and start>=limit-RESERVE):
            need(gate>=previous_proof,"admitted with unpaid predecessor")
            counts["fences"] += 1
        skip = mode in ("pruned","fenced","reserve") and expired
        need(e.get("pruned",False) is skip,"unauthorized pruning")
        if skip:
            need(e["state"]=="discard" and gate==e["writing"]==e["consumed"]==e["finished"],
                 "mutated after pruning")
        hit = i in (case["at"],case["at"]+1)
        need(("flush" in e)==(hit and not skip),"incorrect file exposure")
        if "flush" in e:
            a,b,c,d,f,size,device,body = e["flush"]
            need(gate<=a<=b<=c<=d<=f<=e["writing"] and c-b>=case["ms"]*MS
                 and size==SIZE and type(device)==int and body==sha(e["answer"][-1]),"invalid flush")
            counts.update(flushes=1,flush_ns=f-a)
        counts.update(expired=int(expired),pruned=int(skip),saved_files=int(hit and skip),
                      service_queue_ns=start-e["enqueued"],backpressure_ns=gate-start)
        if e["state"]!="accept":
            need(not set(e)&fields,"proof for discarded work")
            continue
        a,b,c = e["proof_started"],e["proof_ready"],e["accounted"]
        lag = case["proof_ms"] if i==case["proof_at"] else 0
        need(max(previous_proof,e["finished"])<=a<=b<=c<=end and b-a>=lag*MS,
             "confirmation order or intervention")
        previous_proof = c
        if witness is None:
            witness = e["witness_id"]
        need(witness==e["witness_id"] and (writer==witness)==(mode=="serial"),"proof thread")
        if mode=="serial":
            need(c<=release,"serial release before proof")
        depth = 1+sum(done>e["finished"] for done in issued)
        high = max(high,depth)
        issued.append(c)
        due = zero+case["arrivals"][i]
        priority = i in case["priority"]
        counts.update(proofs=1,proof_wait_ns=a-e["finished"],proof_tx_ns=c-b,
                      proof_hold=int(lag>0),posting_crossed=int(limit is not None and c>=limit),
                      posted_priority_late=int(priority and c>due+100*MS),
                      posted_ordinary_late=int(not priority and c>due+25*MS))
    need(len(issued)>0 and (mode not in ("capped","pruned","fenced","reserve") or high<=CAP),"unsafe witness depth")
    counts.update(peak_sum=high,over_cap_windows=int(high>CAP))
    counts["priority_without_timely_proof"] = sum(
        e["state"]!="accept" or e["accounted"]>zero+case["arrivals"][e["index"]]+100*MS
        for e in events if e["index"] in case["priority"])
    counts["ordinary_without_timely_proof"] = sum(
        e["state"]!="accept" or e["accounted"]>zero+case["arrivals"][e["index"]]+25*MS
        for e in events if e["index"] not in case["priority"])
    return counts


def review(work,windows,arms=ARMS):
    groups = {}
    for c,w in zip(work,windows):
        groups.setdefault(c["stratum"],{}).setdefault(c["mode"],Counter()).update(w)
    need(len(groups)==18 and all(g[m]["windows"]==2 for g in groups.values() for m in arms),
         "missing paired trial")
    verdicts = {}
    for m in arms[1:]:
        reasons = []
        for label,g in groups.items():
            candidate,base = g[m],g["serial"]
            if not label.startswith("clear/") and (base["proof_hold"]!=2 or candidate["proof_hold"]!=2):
                reasons.append(label+"/exposure")
            for field in ("priority_missed","ordinary_missed","priority_without_timely_proof",
                          "ordinary_without_timely_proof","posting_crossed","train_late","unserved"):
                if candidate[field]>base[field]:
                    reasons.append(label+"/"+field)
            if candidate["over_cap_windows"]:
                reasons.append(label+"/debt")
        if sum(g[m]["ordinary_missed"] for g in groups.values())>=sum(g["serial"]["ordinary_missed"] for g in groups.values()):
            reasons.append("no ordinary gain")
        verdicts[m] = dict(status="reject" if reasons else "review",reasons=reasons,restore="serial",release=False)
    return verdicts
