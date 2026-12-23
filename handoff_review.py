"""Independent accounting over raw request, worker, approval and delivery receipts."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import struct
import sys

from engine_path import expected,versions
from delivery_protocol import delivery_contract,schedule
from delivery_gate import contract as live_contract,audit_frames,turn_contract
from delivery_turn import compare_turn,verify_turn
import pressure_overlap
import irregular
import proof_pipeline
import proof_holdout
import proof_review
from pressure_retest import SUPPORTED,blocks,retest_contract,target_record,verdict
from delivery_pressure import confirmed_contract,pressure_contract,pressure_schedule
from pressure_review import accounting,verify_manifests,decisions as pressure_decisions,verify_pressure
from delivery_lanes import LANES,STALL_MS,lane_contract,lane_schedule
from handoff_contract import ARRIVALS,ASK,DELAYS,EXPIRES,MS,REVOKE,ROLLBACK,SLO,cases,contract
from slot_protocol import sha
from slot_review import header,need


def checkpoint(source):
    model = source["weights"]
    shape = {"embed.weight":(17,16),"net.1.weight":(64,64),"net.1.bias":(64,),
             "net.3.weight":(8,64),"net.3.bias":(8,)}
    need(set(model)==set(shape),"missing layer")
    h = sha256()
    for name,dims in shape.items():
        t = model[name]
        need(len(t)==dims[0] and (len(dims)==1 or all(len(row)==dims[1] for row in t)),"layer shape")
        flat = t if len(dims)==1 else sum(t,[])
        h.update(name.encode())
        h.update(struct.pack("<"+"f"*len(flat),*flat))
    digest = h.hexdigest()
    catalog = source["catalog"]
    need(catalog["pid"]==source["workers"][0][0] and catalog["ort"]=="1.22.1"
         and catalog["width"]==[64,4] and digest==catalog["versions"]["joint"]["weights"],"model transfer")
    return digest


def validate_case(case,row,bound,gen,base,previous):
    begin,end = row["begin"],row["finish"]
    start,done,result = row["probe"]
    need(row["input"]==sha(case) and previous<row["ready"]<=start<done<=begin<end
         and result==expected(0),"preflight")
    grant = row["approval"]
    asked,issued,sent,used = grant["asked"],grant["issued"],grant["sent"],row["applied"]
    lag,delivery = DELAYS[case["approval"]]
    need(grant["scope"]==sha([bound,gen]) and grant["probe"]==result and
         begin+ASK<=asked<=issued<=sent<=used<=end and issued-asked>=lag*MS and sent-issued>=delivery*MS,
         "authority or timing")
    cutoff = begin+EXPIRES
    valid = issued<cutoff and used<cutoff
    decision = "active" if valid else ("expired_at_issue" if issued>=cutoff else "expired_at_use")
    need(decision==row["decision"],"late activation")
    tr = row["training"]
    due = begin+case["train"]
    need(due<=row["train_sent"]<=tr["start"]<tr["end"]<=end and tr["initial"]==base
         and len(tr["steps"])==12 and tr["result"]["version"]==13
         and tr["result"]["exact_matches"]==32 and tr["result"]["digest"]!=base,"training")
    last = tr["start"]
    for number,(version,stamp) in enumerate(tr["steps"],2):
        need(version==number and last<stamp<tr["end"],"training clock")
        last = stamp
    mode = case.get("mode")
    local = mode=="standby" or mode in LANES+SUPPORTED
    if mode:
        need(row["storage"]==["delete" if mode=="inline" else "wal",2] and
             row["reserve"]==(expected(0) if local else None),"durability or standby")
    events = row["events"]
    need(len(events)==len(ARRIVALS),"lost requests")
    counts = Counter(dict(windows=1,offered=len(events),updates=12,train_late=int(tr["start"]-due>75*MS)))
    accepted,pending = [],[]
    prev = idle = begin
    overlap = False
    lane_ids,lane_clocks = {},{}
    split = mode in LANES and mode.startswith("split")
    need((row.get("second")==["wal",2])==(split or mode in SUPPORTED),"second store")
    for i,(e,offset) in enumerate(zip(events,case.get("arrivals",ARRIVALS))):
        key = f"{gen}/{i}"
        dispatch = e["dispatch"]
        need(e["index"]==i and max(begin+offset,prev)<=dispatch<end,"request sequence")
        prev = dispatch
        active = valid and dispatch>=used
        if active and dispatch<begin+ROLLBACK:
            epoch,until = 1,begin+ROLLBACK
        elif case["old"]=="revoke" and dispatch>=begin+REVOKE:
            epoch,until = None,None
        else:
            epoch = 2 if active else 0
            until = None if case["old"]=="retain" else begin+REVOKE
        if epoch is None and local and i in (32,48) and dispatch<begin+640*MS:
            epoch,until = 3,begin+640*MS
        need(e["epoch"]==epoch and e["limit"]==until,"unauthorized route")
        if epoch is None:
            need(set(e)=={"index","dispatch","epoch","limit","state"},"frozen execution")
            state = "frozen"
        else:
            checked,returned,consumed = e["checked"],e["returned"],e["consumed"]
            need(max(idle,dispatch)<=checked<=returned<=consumed<=end,"worker timeline")
            idle = returned
            if until is not None and checked>=until:
                need(e["answer"] is None,"execution after withdrawal")
                state = "stopped"
            else:
                worker,started,completed,correct,index,g,epoch_id,model,body = e["answer"]
                need(checked<=started<completed<=returned and
                     [worker,correct,index,g,epoch_id,model,body]==
                     [0,64,i,gen,epoch,(versions("decoder-replace")+["joint-torch"])[epoch],expected(i)],"inference receipt")
                if (i,epoch) in ((18,0),(39,1)):
                    need(returned>=begin+(225 if i==18 else 445)*MS,"missing delay")
                overlap |= started<tr["end"] and completed>tr["start"]
                counts["computed"] += 1
                counts["candidate"] += int(epoch==1)
                finished = consumed
                if mode:
                    finished = e["finished"]
                    need(returned<=e["writing"]<=consumed<=finished<=end,"unverified commit")
                    if mode in LANES:
                        lane = "priority" if split and i%16==0 else "normal"
                        ident = lane_ids.setdefault(lane,e["writer_id"])
                        need(e["lane"]==lane and ident==e["writer_id"] and
                             returned<=e["enqueued"]<=e["started"]<=e["writing"],"writer timeline")
                        lane_clocks.setdefault(lane,[]).append((e["enqueued"],e["started"],finished))
                        if i==15 and mode.endswith("_delay"):
                            need(e["writing"]-e["started"]>=STALL_MS*MS,"ordinary delay missing")
                            counts["injected"] += 1
                        if i==16:
                            counts["wait16_ns"] += e["started"]-e["enqueued"]
                            counts["seen16"] += 1
                    counts["commit_ns"] += finished-e["writing"]
                    counts["voided"] += int(until is not None and consumed<until<=finished)
                    counts["standby_calls"] += int(epoch==3)
                state = "discard" if until is not None and finished>=until else "accept"
                if state=="discard" and completed<until<=returned:
                    counts["rollback_crossing" if epoch==1 else "revocation_crossing"] += 1
        need(e["state"]==state,"incorrect disposition")
        counts[state] += 1
        if state=="accept":
            accepted.append([key,consumed,body])
            counts["late"] += int(finished>begin+offset+SLO["batch_ms"]*MS)
            if mode:
                counts["dispatch_late"] += int(dispatch>begin+offset+25*MS)
                counts["standby_accepted"] += int(epoch==3)
        else:
            pending.append(key)
        priority = i in case["priority"] if "priority" in case else i%16==0
        if priority:
            counts["priority_missed"] += int(state!="accept" or finished>begin+offset+100*MS)
        elif mode:
            counts["ordinary_missed"] += int(state!="accept" or finished>begin+offset+25*MS)
    if mode in LANES:
        need(counts["seen16"]==1 and counts["injected"]==int(mode.endswith("_delay")),
             "incomplete writer comparison")
        for intervals in lane_clocks.values():
            prev_end = 0
            for _,started,finished in sorted(intervals):
                need(prev_end<=started,"writer overlap")
                prev_end = finished
        need(len(lane_ids)==len(set(lane_ids.values()))==1+int(split),"unproven isolation")
    if mode in proof_pipeline.EXTENDED:
        counts.update(proof_review.audit(case,row))
    elif mode in SUPPORTED:
        counts.update(verify_pressure(case,row))
    counts["overlap"] = int(overlap)
    counts["unserved"] = len(pending)
    return decision,counts,accepted,pending


def source_review(fixed,source,commit,run,paired=False):
    live = paired in ("live","turn")
    repeat = paired in ("retest","overlap")
    pressure = repeat or paired in ("pressure","confirmed","irregular","pipeline","holdout")
    rule = {"holdout":proof_holdout.contract,"pipeline":proof_pipeline.contract,"irregular":irregular.contract,"turn":turn_contract,"overlap":pressure_overlap.contract,"live":live_contract,"retest":lambda c,r:retest_contract(c,r,fixed["plan"]),"confirmed":confirmed_contract,"pressure":pressure_contract,"lanes":lane_contract,
            True:delivery_contract,False:contract}[paired]
    need(sha(fixed)==sha(rule(commit,run)),"changed experiment")
    base = header(source,fixed,"a")
    identity = checkpoint(source)
    need(re.fullmatch("[0-9a-f]{64}",source["boot"]),"host")
    draw = pressure_schedule if pressure else lane_schedule if paired=="lanes" else schedule if paired else cases
    bound = sha([sha(fixed),source["seed"],"source"])
    if paired=="holdout":
        work = list(proof_holdout.schedule(source["seed"]))
    elif paired=="pipeline":
        work = list(proof_pipeline.schedule(source["seed"]))
    elif paired=="irregular":
        work = list(irregular.schedule(source["seed"]))
    elif paired=="overlap":
        work = list(pressure_overlap.blocks(source["seed"]))
    elif live:
        work,transitions = audit_frames(source,bound,paired=="turn")
    else:
        work = list(blocks(source["seed"],fixed) if repeat else draw(source["seed"]))
    previous = 0
    need(len(work)==len(source["records"])==(len(fixed["steering"]) if live else 144 if pressure else 96 if paired else 18),"incomplete schedule")
    billed,outstanding = [],[]
    totals,decisions,groups = Counter(),Counter(),{}
    methods,orders,strata = {},{},{}
    windows = []
    for generation,(case,row) in enumerate(zip(work,source["records"]),1):
        choice,counts,accepted,pending = validate_case(case,row,bound,generation,base,previous)
        if paired in ("pipeline","holdout"):
            windows.append(counts)
        elif paired=="irregular":
            counts.update(accounting(row,case))
            counts.update(irregular.audit(case,row))
            windows.append(counts)
        elif paired in ("confirmed","retest","live","overlap","turn"):
            counts.update(accounting(row))
        if live:
            counts.update(verify_turn(case,row))
            windows.append(counts)
        if repeat:
            counts.update(target_record(case,row))
            name = case["stratum"]
            orders.setdefault((name,case["repeat"]),{}).setdefault(case["reverse"],[]).append(case["mode"])
            strata.setdefault(name,{}).setdefault(case["mode"],Counter()).update(counts)
        billed.extend(accepted)
        outstanding.extend(pending)
        previous = row["finish"]
        totals.update(counts)
        decisions[choice] += 1
        name = case["approval"]+"/"+case["old"]
        if paired:
            methods.setdefault(case["mode"],Counter()).update(counts)
            name += "/"+case["mode"]
            if pressure:
                name = case.get("stratum",case["site"])+"/"+name
            if not live and (generation-1)%(3 if pressure and not repeat and paired not in ("pipeline","holdout") else 4):
                need(row["training"]["result"]==source["records"][generation-2]["training"]["result"],
                     "paired training drift")
        groups.setdefault(name,Counter()).update(counts)
    need(sorted(billed)==source["accepted"] and source["closed"]>=previous,"unsealed ledger")
    need(billed and outstanding and totals["rollback_crossing"] and totals["revocation_crossing"]
         and set(decisions)=={"active","expired_at_issue","expired_at_use"},"unexercised boundary")
    if paired in ("confirmed","irregular","pipeline","holdout") or repeat:
        verify_manifests(bound,work,billed,outstanding,source.get("manifests"),fixed["modes"])
    if live:
        verify_manifests(bound,[dict(mode="routing") for _ in work],billed,outstanding,
                         source.get("manifests"),fixed["modes"])
    order = dict(seal=sha(fixed),source=sha(source),boot=source["boot"],owner="successor",
                 keys=outstanding,weights=identity,backend="joint-torch",generation=2,release=False)
    report = dict(totals=totals,decisions=decisions,groups=groups)
    if paired in ("pipeline","holdout"):
        report.update(modes=methods,reviews=proof_review.review(work,windows,fixed["modes"]))
    elif paired=="irregular":
        report.update(modes=methods,reviews=irregular.review(work,windows))
    elif live:
        report.update(transitions=transitions,modes=methods)
        if paired=="turn":
            report["turn"] = compare_turn(work,source["records"],windows)
    elif repeat:
        report["reviews"] = verdict(strata,methods,orders,fixed["modes"])
        report["modes"] = methods
    elif pressure:
        report["reviews"] = pressure_decisions(groups)
    elif paired:
        report["modes"] = methods
        report["reviews"] = {}
        comparisons = (("inline","wal"),("wal","writer"),("writer","standby"))
        if paired=="lanes":
            comparisons = (("pool","split"),("pool_delay","split_delay"))
        for old,new in comparisons:
            reasons = []
            for name,stats in groups.items():
                if name.endswith("/"+new):
                    before = groups[name.rsplit("/",1)[0]+"/"+old]
                    for metric in ("train_late","ordinary_missed","priority_missed"):
                        if stats[metric]>before[metric]:
                            reasons.append(name+"/"+metric)
            if methods[new]["priority_missed"] or methods[new]["train_late"]:
                reasons.append("protected service or training")
            if (methods[new]["unserved"]+methods[new]["late"]>=
                    methods[old]["unserved"]+methods[old]["late"]):
                reasons.append("no strict delivery improvement")
            if new=="standby" and not methods[new]["standby_accepted"]:
                reasons.append("no standby exposure")
            report["reviews"][new] = dict(status="reject" if reasons else "review",
                                           reasons=reasons,restore=old)
    return order,report


def compare(source,target,fixed,commit,run,paired=False):
    order,report = source_review(fixed,source,commit,run,paired)
    need(target["grant"]==sha(order) and target["boot"]!=source["boot"]
         and re.fullmatch("[0-9a-f]{64}",target["boot"]) and target["release"] is False
         and target["denied"]==[None,None] and target["quota"]==source["quota"]
         and target["runtime"]==source["runtime"],"successor identity or stale grant")
    setup = target["setup"]
    need(setup["weights"]==order["weights"] and setup["probe"]==expected(0)
         and setup["key"]==order["backend"],"incorrect replacement")
    keys = order["keys"]
    need(len(target["results"])==len(target["repeats"])==len(keys),"incomplete handoff")
    billed = []
    last = setup["ready"]
    for key,response,repeat in zip(keys,target["results"],target["repeats"]):
        identity,begin,done,body,state,stamp = response
        need(identity==key and state=="accept" and last<=begin<done<=stamp<=target["closed"]
             and body==expected(int(key.split("/")[-1])) and repeat==["repeat",stamp],"recovery accounting")
        billed.append([key,stamp,body])
        last = done
    combined = source["accepted"]+billed
    need(sorted(billed)==target["accepted"] and len({x[0] for x in combined})==len(combined)==report["totals"]["offered"],
         "incomplete or duplicate bill")
    stats = report["totals"]
    report.update(recovered=len(billed),billable=len(combined),retries=len(keys),
                  discarded_compute=stats["computed"]+len(billed)-len(combined),
                  original_misses=stats["unserved"]+stats["late"],release=False)
    return report


if __name__=="__main__":
    def read(tag):
        return json.loads(Path("slot-"+tag+".json").read_bytes())
    fixed,source = read("seal"),read("a")
    paired = {"holdout":"holdout","pipeline":"pipeline","irregular":"irregular","turn":"turn","overlap":"overlap","live":"live","retest":"retest","pressure":"pressure","confirmed":"confirmed","lanes":"lanes","paired":True,
              "":False}[sys.argv[1].partition("-")[2]]
    if sys.argv[1].partition("-")[0]=="grant":
        permit,stats = source_review(fixed,source,*sys.argv[2:],paired=paired)
        Path("slot-grant.json").write_text(json.dumps(permit,sort_keys=True)+"\n")
        print(json.dumps(stats,indent=2))
    else:
        result = compare(source,read("b"),fixed,*sys.argv[2:],paired=paired)
        need(read("grant")==source_review(fixed,source,*sys.argv[2:],paired=paired)[0],"altered recovery order")
        print(json.dumps(result,indent=2))
