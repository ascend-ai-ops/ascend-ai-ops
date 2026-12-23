"""Rebuild the dispatch history from the order, online service clocks and persisted receipts."""
import json
import re


def require(value,reason):
    if not value:
        raise ValueError(reason)


def same(a,b):
    return json.dumps(a,sort_keys=True,allow_nan=False)==json.dumps(b,sort_keys=True,allow_nan=False)


def audit(d,run):
    log = d.get("dispatch")
    require(type(log)==dict and set(log)=={"events","exits","entries","scope"} and
            log["scope"]==["blue","train-1",run],"dispatch scope")
    exits = log["exits"]
    (first,code),(second,normal) = exits
    require(same([code,normal],[75,0]) and first!=second and all(type(x)==int and x>0
            and str(x) not in d["owners"] for x in (first,second)),"worker transition")
    events = log["events"]
    require(len(events)==23,"missing dispatch records")
    worker,index,last = first,0,0
    pairs = {a[0]:a for a in d["alarms"]}
    entries = []
    nonces = {r["nonce"] for r in d["probes"]}
    require(len(nonces)==6 and all(re.fullmatch("[0-9a-f]{32}",n) for n in nonces),"probe identity")
    for row in d["probes"]:
        phase,nonce,seen = row["phase"],row["nonce"],row["seen"]
        require(last<seen,"observation order")
        def step(op,result,answer=None,fresh=False):
            nonlocal index,last
            item = events[index]
            index += 1
            at = item["at"]
            moment,identity = seen,nonce
            if fresh:
                moment,identity = item["seen"],item["nonce"]
                require(type(moment)==int and last<moment<at and identity not in nonces and
                        re.fullmatch("[a-f0-9]{32}",identity),"replayed fresh grant")
            require(type(at)==int and max(last,moment)<at and same(item,
                dict(at=at,op=op,phase=phase,pid=worker,nonce=identity,seen=moment,
                     outcome=result,receipt=answer)),"dispatch "+op+" "+phase)
            last = at
            return at
        grant = step("reserve","reserved")
        require(grant-seen<250_000_000,"stale reservation")
        if phase=="revoked":
            step("withdraw","revoked")
        if phase in ("expired","revoked"):
            require(step("claim",phase)==row["checked"],"negative probe")
            entries.append([phase,nonce,phase,None])
            continue
        alarm = pairs[phase]
        require(grant==alarm[3] and step("claim","claimed")==row["checked"]<alarm[4],"claim clock")
        receipt = dict(end=alarm[4],ids=alarm[6])
        end = step("finish","completed",receipt)
        require(alarm[4]<end<grant+5_000_000_000,"completion clock")
        entries.append([phase,nonce,"completed",receipt])
        if phase=="other_free":
            worker = second
            gap = step("lookup","resolved",receipt)-end
        step("claim","duplicate")
        if phase=="other_free":
            step("reserve","duplicate",fresh=True)
        require(last<alarm[5],"reply before completion")
    require(index==len(events) and same(entries,log["entries"]),"unreconciled dispatch records")
    return dict(dispatch_restarts=1,recovered_receipts=1,rejected_replays=5,
                recovery_gap_ns=gap,restarted_pair_ns=pairs["other_free"][5]-pairs["other_free"][2])
