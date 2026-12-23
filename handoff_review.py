"""Independent accounting over raw request, worker, approval and delivery receipts."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import struct
import sys

from engine_path import expected,versions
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
    events = row["events"]
    need(len(events)==len(ARRIVALS),"lost requests")
    counts = Counter(dict(windows=1,offered=len(events),updates=12,train_late=int(tr["start"]-due>75*MS)))
    accepted,pending = [],[]
    prev = idle = begin
    overlap = False
    for i,(e,offset) in enumerate(zip(events,ARRIVALS)):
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
                     [0,64,i,gen,epoch,versions("decoder-replace")[epoch],expected(i)],"inference receipt")
                if (i,epoch) in ((18,0),(39,1)):
                    need(returned>=begin+(225 if i==18 else 445)*MS,"missing delay")
                overlap |= started<tr["end"] and completed>tr["start"]
                counts["computed"] += 1
                counts["candidate"] += int(epoch==1)
                state = "discard" if until is not None and consumed>=until else "accept"
                if state=="discard" and completed<until<=returned:
                    counts["rollback_crossing" if epoch==1 else "revocation_crossing"] += 1
        need(e["state"]==state,"incorrect disposition")
        counts[state] += 1
        if state=="accept":
            accepted.append([key,consumed,body])
            counts["late"] += int(consumed>begin+offset+SLO["batch_ms"]*MS)
        else:
            pending.append(key)
        if i%16==0:
            counts["priority_missed"] += int(state!="accept" or consumed>begin+offset+100*MS)
    counts["overlap"] = int(overlap)
    counts["unserved"] = len(pending)
    return decision,counts,accepted,pending


def source_review(fixed,source,commit,run):
    need(sha(fixed)==sha(contract(commit,run)),"changed experiment")
    base = header(source,fixed,"a")
    identity = checkpoint(source)
    need(re.fullmatch("[0-9a-f]{64}",source["boot"]),"host")
    work = list(cases(source["seed"]))
    bound = sha([sha(fixed),source["seed"],"source"])
    previous = 0
    need(len(work)==len(source["records"])==18,"incomplete schedule")
    billed,outstanding = [],[]
    totals,decisions,groups = Counter(),Counter(),{}
    for generation,(case,row) in enumerate(zip(work,source["records"]),1):
        choice,counts,accepted,pending = validate_case(case,row,bound,generation,base,previous)
        billed.extend(accepted)
        outstanding.extend(pending)
        previous = row["finish"]
        totals.update(counts)
        decisions[choice] += 1
        groups.setdefault(case["approval"]+"/"+case["old"],Counter()).update(counts)
    need(sorted(billed)==source["accepted"] and source["closed"]>=previous,"unsealed ledger")
    need(billed and outstanding and totals["rollback_crossing"] and totals["revocation_crossing"]
         and set(decisions)=={"active","expired_at_issue","expired_at_use"},"unexercised boundary")
    order = dict(seal=sha(fixed),source=sha(source),boot=source["boot"],owner="successor",
                 keys=outstanding,weights=identity,backend="joint-torch",generation=2,release=False)
    return order,dict(totals=totals,decisions=decisions,groups=groups)


def compare(source,target,fixed,commit,run):
    order,report = source_review(fixed,source,commit,run)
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
    need(sorted(billed)==target["accepted"] and len({x[0] for x in combined})==len(combined)==18*64,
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
    if sys.argv[1]=="grant":
        permit,stats = source_review(fixed,source,*sys.argv[2:])
        Path("slot-grant.json").write_text(json.dumps(permit,sort_keys=True)+"\n")
        print(json.dumps(stats,indent=2))
    else:
        result = compare(source,read("b"),fixed,*sys.argv[2:])
        need(read("grant")==source_review(fixed,source,*sys.argv[2:])[0],"altered recovery order")
        print(json.dumps(result,indent=2))
