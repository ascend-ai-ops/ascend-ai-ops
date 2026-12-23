"""Equal event budgets. The only change between proposers is the development stream."""
import json
from pathlib import Path
from statistics import median
import time

from alarm_review import require
from clock_review import DEADLINE,p95
from command_evidence import load
from cut_review import fingerprint
from dispatch_policy import POLICIES,Ready
from holdout import schedule

BUDGET = dict(candidates=3,windows=12,events=8640,retries=0,selected=1,max_cpu_ns=5_000_000_000)
GOAL = dict(previous="G0-completions",target="G1-protected-wait",approver="lab-fixture",
            deadline_ns=DEADLINE,wait_reduction_pct=10,minimum_training_pct=90,
            cost_ceiling_pct=110,draws=2,required_wins_per_draw=8,release=False)


def compress(items,costs):
    # Gather the 60 original requests which previously needed retries. Preserve
    # the recorded retry delays; compress original spacing below service time.
    ids = {rid for _,rid,_,retry in items if retry}
    originals = {rid:t for t,rid,_,retry in items if not retry}
    start = min(originals[i] for i in ids)
    gap = max(1,int(median(costs)//2))
    ranked = {k:j for j,k in enumerate(sorted(ids))}
    shifted = []
    for t,rid,chunk,retry in items:
        new = start+ranked[rid]*gap+t-originals[rid] if rid in ids else t
        shifted.append([new,rid,chunk,retry])
    return sorted(shifted)


def simulate(items,costs,policy):
    queue = Ready(items,policy)
    first = {rid:t for t,rid,_,retry in items if not retry}
    lost = {rid for _,rid,_,retry in items if retry}
    credited = set()
    waits = []
    now = 0
    for cost in costs:
        now = max(now,queue.next_due())
        due,rid,_,retry = items[queue.choose(now)]
        waits.append(now-due)
        now += cost
        if (rid not in lost or retry) and now<=first[rid]+DEADLINE:
            credited.add(rid)
    return dict(total=len(credited),protected=sum(i%5==0 for i in credited),wait=p95(waits))


def generate(dev,method):
    require(method in ("P0","P1"),"method")
    cases = []
    for group in sorted(dev["samples"]):
        sample = dev["samples"][group]
        items = schedule(sample["seed"],"retry")
        direct, = [r["receipt"] for r in sample["trials"] if r["receipt"]["mode"]=="direct"]
        for w in direct["runs"]:
            costs = [finish-start for _,start,finish,_ in w["records"]]
            tasks = compress(items,costs) if method=="P1" else items
            cases.append((tasks,costs))
    require(len(cases)==12 and all(len(t)==len(c)==240 for t,c in cases),"development budget")
    table = {p:[simulate(t,c,p) for t,c in cases] for p in POLICIES}
    def rank(p):
        rows = table[p]
        return sum(x["protected"] for x in rows),sum(x["total"] for x in rows),-sum(x["wait"] for x in rows)
    selected = max(POLICIES,key=rank)
    return dict(method=method,parent="fifo",selection=selected,work=fingerprint(cases),scores=table,
                budget=BUDGET,used=len(table)*sum(len(t) for t,_ in cases))


def seal(rev,key):
    _,dev = load()
    proposals,cpu = {},{}
    for method in ("P0","P1"):
        begin = time.process_time_ns()
        proposals[method] = generate(dev,method)
        cpu[method] = time.process_time_ns()-begin
        require(0<cpu[method]<=BUDGET["max_cpu_ns"],"proposal timeout")
    return dict(rev=rev,run=key,development=dev["key"],goal=GOAL,proposals=proposals,proposal_ns=cpu)


if __name__=="__main__":
    import sys
    record = seal(*sys.argv[1:])
    Path("selection.json").write_text(json.dumps(record,sort_keys=True))
    print(json.dumps({k:p["selection"] for k,p in record["proposals"].items()}))
