"""Independent arithmetic over the frozen trial, before any selection or release."""
from collections import deque
import json
from math import ceil
from pathlib import Path
import re
from statistics import median
import sys

from slot_protocol import ARMS, MS, REGIMES, SLO, SPAN, contract, design, sha


def need(ok,why):
    if not ok:
        raise ValueError(why)


def integer(*values):
    need(all(type(x)==int and x>0 for x in values),"clock")


def verify_queue(row):
    from slot_queue import LIMIT
    admissions = row["admissions"]
    calls = row["calls"]
    need(len(admissions)==len(calls),"incomplete admissions")
    upcoming = deque(i for i,x in enumerate(calls) if x[1]==0)
    prioritize = row.get("prioritize",True)
    urgent,normal,inflight = deque(),deque(),deque()
    last = 0
    passed = 0
    ordered = deque(sorted(upcoming,key=lambda i:calls[i][0]))
    while ordered:
        i = ordered.popleft()
        sent,_,begin,end,_ = calls[i]
        while upcoming and admissions[upcoming[0]]<=sent:
            j = upcoming.popleft()
            (urgent if prioritize and j%16==0 else normal).append(j)
        if i%16==0 and normal and normal[0]<i:
            passed += 1
        need((urgent or normal) and (urgent or normal).popleft()==i,"priority order")
        if row.get("merge_limit")==2 and i%16 and normal and normal[0]%16:
            j = normal.popleft()
            need(ordered and ordered.popleft()==j and calls[j][:4]==calls[i][:4],"invalid merge")
        while inflight and inflight[0]<=sent:
            inflight.popleft()
        need(len(inflight)<LIMIT and last<=begin,"primary depth or overlap")
        inflight.append(end)
        last = end
    return passed


def one(case,row,base,replica_digest=None):
    arm = row["arm"]
    begin,end = row["begin"],row["finish"]
    due = begin+case["arrival"]
    stop = begin+SPAN
    sent = row["train_sent"]
    tr = row["training"]
    integer(begin,end,sent,tr["start"],tr["end"])
    need(begin<due<=sent<=tr["start"]<tr["end"]<=end and stop<=end,"training clock")
    need(tr["initial"]==base and len(tr["steps"])==12,"initial checkpoint or count")
    last = tr["start"]
    for step,(version,t) in enumerate(tr["steps"],2):
        integer(t,version)
        need(version==step and last<t<tr["end"],"training trajectory")
        last = t
    result = tr["result"]
    need(result["version"]==13 and re.fullmatch("[a-f0-9]{64}",result["digest"])
         and result["digest"]!=base and 0<=result["expected_reward"]<=1
         and 0<=result["exact_matches"]<=32,"training result")
    updates = sum(t<=stop for _,t in tr["steps"])
    pairs = row["observations"]
    need(len(pairs)<=2 and (not pairs if arm=="reuse" else bool(pairs)),"missing observations")
    last = tr["end"]
    for idx,(stamp,empty) in enumerate(pairs):
        integer(stamp)
        need(last+int(idx>0)*100*MS<=stamp<=end and empty is True,"slot not idle")
        last = stamp
    slots = {s["serial"]:s for s in row["slots"]}
    first = arm=="snapshot" or (arm=="yield" and case["notice"]>=350*MS)
    need(len(slots)==len(row["slots"]) and set(slots)<={1,2} and (1 in slots)==first
         and (arm!="reuse" or not slots),"launch protocol")
    previous = begin
    occupancy = 0
    for k,s in slots.items():
        index,start,ready,digest = s["launch"]
        integer(index,start,ready,s["sent"],s["close"],s["drained"])
        need(index==k and digest==(base if replica_digest is None else replica_digest) and previous<=s["sent"]<=start<ready<=s["drained"]<=end
             and s["sent"]<=s["close"]<=s["drained"],"lifecycle")
        if "available" in s:
            need(ready<=s["available"]<=s["close"],"premature serving")
        if k==1:
            lower = 900*MS if arm=="snapshot" else min(case["arrival"],case["notice"]-100*MS)
            need(begin+lower<=s["close"]<=sent and s["drained"]<=tr["start"],"training collision")
        else:
            need(len(pairs)==2 and last<=s["sent"] and s["sent"]<stop-249*MS
                 and stop<=s["close"],"insufficient stable capacity")
        occupancy += s["drained"]-start
        previous = s["drained"]
    need(len(row["calls"])==len(case["due"]),"dropped requests")
    bounded = "admissions" in row
    if bounded:
        verify_queue(row)
    busy = {0:begin,1:begin,2:begin}
    delays = []
    protected = miss = contributed = attempts = 0
    prev = begin
    for i,(offset,call) in enumerate(zip(case["due"],row["calls"])):
        dispatch,worker,start,done,correct = call
        integer(dispatch,start,done,correct)
        want = begin+offset
        admit = row["admissions"][i] if bounded else dispatch
        integer(admit)
        need(type(worker)==int and worker in (0,1,2) and prev<=admit
             and want<=admit<=dispatch<=start<done<=end
             and ((bounded and worker==0) or busy[worker]<=start) and correct==64,"command receipt")
        expected = 0
        if i%2:
            for k,s in slots.items():
                if s.get("available",end+1)<=admit<s["close"]:
                    expected = k
        need(worker==expected and (not worker or admit==dispatch),"routing")
        if worker:
            slot = slots[worker]
            need(slot["launch"][2]<=start<done<=slot["drained"],"outside replica")
            attempts += 1
        busy[worker] = done
        prev = admit
        latency = done-want
        delays.append(latency)
        missed = latency>SLO["batch_ms"]*MS
        protected += int(i%16==0 and latency>SLO["priority_ms"]*MS)
        miss += int(missed)
        contributed += int(worker!=0 and not missed)
    total = len(delays)
    return dict(arm=arm,p95=sorted(delays)[ceil(.95*total)-1],offered=total,miss=miss,priority=protected,
                updates=updates,wait=tr["start"]-due,train_queue=tr["start"]-sent,
                active_ns=occupancy,replica=attempts,productive=contributed,
                ready_ns=sum(x["launch"][2]-x["sent"] for x in slots.values()))


def header(report,seal,sample):
    seed = report["seed"]
    need(report["seal"]==sha(seal) and report["sample"]==sample and sample in ("a","b")
         and type(seed)==int and 0<=seed<2**48 and report["release"] is False,"identity")
    need(report["quota"]=="200000 100000" and report["remaining"]==1 and
         report["runtime"]==["2.7.1+cpu","2.56.0"],"resource envelope")
    first,second = report["workers"]
    need(first[0]!=second[0] and first[1]=="online" and second[1]=="shared"
         and first[2]==second[2] and first[2]["version"]==1 and first[2]["exact_matches"]==32
         and re.fullmatch("[a-f0-9]{64}",first[2]["digest"]),"worker baseline")
    return first[2]["digest"]


def audit(report,seal,sample):
    base = header(report,seal,sample)
    design_rows = design(report["seed"],sample)
    need(len(report["rows"])==len(design_rows)==8,"missing scenario")
    previous = 0
    tables = []
    for pair,case in zip(report["rows"],design_rows):
        trials = pair["trials"]
        need(pair["input"]==sha(case) and [x["arm"] for x in trials]==case["order"],"changed input")
        need(len({sha(x["training"]["result"]) for x in trials})==1,"training quality drift")
        table = {}
        for x in trials:
            need(previous<x["begin"],"overlapping windows")
            previous = x["finish"]
            table[x["arm"]] = one(case,x,base)
        tables.append((case["scenario"],table))
    return tables


def compare(a,b,seal,commit,run):
    need(sha(seal)==sha(contract(commit,run)) and a["seed"]!=b["seed"],"seal or draw")
    both = audit(a,seal,"a")+audit(b,seal,"b")
    totals = {}
    for arm in ARMS:
        rows = [t[arm] for _,t in both]
        for regime in REGIMES:
            positions = sorted(list(t).index(arm) for name,t in both if name==regime)
            need(positions==[0,1,2,3],"position imbalance")
        stats = {key:sum(v[key] for v in rows) for key in
                 ("offered","miss","priority","updates","replica","productive","active_ns","ready_ns")}
        stats.update(max_wait=max(r["wait"] for r in rows),
                     median_p95=median(r["p95"] for r in rows),
                     wait_misses=sum(r["wait"]>SLO["train_wait_ms"]*MS for r in rows),
                     per_regime={regime:dict(miss=sum(t[arm]["miss"] for n,t in both if n==regime),
                                 max_wait=max(t[arm]["wait"] for n,t in both if n==regime))
                                 for regime in REGIMES})
        totals[arm]=stats
    return dict(windows=len(both)*4,totals=totals,release=False)


if __name__=="__main__":
    def read(name):
        return json.loads(Path(name+".json").read_bytes())
    print(json.dumps(compare(read("slot-a"),read("slot-b"),read("slot-seal"),*sys.argv[1:]),indent=2))
