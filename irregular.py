"""Compare calendar reservations with fallible advance notices on the same arrivals."""
from collections import Counter
from itertools import product
from random import Random
from time import monotonic_ns as clock

from delivery_pressure import confirmed_contract
from handoff_contract import MS,REVOKE
from slot_review import need

ARMS = ("plain","fixed","notice")
# Number announced at the ordinary request, number that actually arrive.
TRAFFIC = {"near":(1,1),"late":(1,1),"absent":(0,0),
           "cancelled":(1,0),"burst":(2,2),"unannounced":(0,1)}
RAY = "de511ca906b36322e703402f69d5d68170c8ac8a"


def contract(commit,run):
    spec = confirmed_contract(commit,run)
    for key in ("arrivals","priority_db","probes"):
        spec.pop(key)
    return dict(spec,irregular=True,modes=list(ARMS),traffic=TRAFFIC,pressure=["flush"],
                sample_ns=4*MS,ray=RAY,shard="slot modulo 16",notice_budget_ns=20*MS,
                fixed_end_ns=168*MS,priority="per request",release=False)


def schedule(seed):
    rng = Random(seed)
    groups = list(product(TRAFFIC,(0,73),("retain","revoke")))
    rng.shuffle(groups)
    for j,(traffic,delay,old) in enumerate(groups):
        hint,actual = TRAFFIC[traffic]
        arrivals = [0]+[10*i+rng.randint(-4,4) for i in range(1,64)]
        arrivals[15] = rng.randint(146,151)
        arrivals[16] = arrivals[15]+(rng.randint(19,26) if traffic=="late" else rng.randint(5,11))
        arrivals[17] = arrivals[16] if actual==2 else max(arrivals[16]+1,arrivals[17])
        arrivals[18] = rng.randint(181,185)
        urgent = [0,*range(16,16+actual),32,48]
        approval = "prompt" if old=="retain" else ("deliver_late" if list(TRAFFIC).index(traffic)%2 else "issue_late")
        profile = f"{traffic}/{old}/{delay}"
        task = dict(stratum=profile,site="flush",at=15,ms=delay,old=old,approval=approval,
                    train=rng.randint(80,130)*MS,priority=urgent,hint=hint,
                    arrivals=[a*MS for a in arrivals])
        order = ARMS[j%3:]+ARMS[:j%3]
        for reverse in (False,True):
            for mode in (order[::-1] if reverse else order):
                yield dict(task,mode=mode,reverse=reverse)


class Admission:
    """Only already collected replies, one fallible hint and the request's own due time."""
    def __init__(self,backend,origin,policy):
        self.backend,self.origin,self.policy = backend,origin,policy
        self.waiting = None
        self.seen = set()

    def submit(self,event,args,site,delay):
        i = event["index"]
        if self.policy=="fixed" or event["priority"]:
            self.seen.add(i)
        if i==15:
            now = clock()
            event["decision_ns"] = now
            count = {"plain":0,"fixed":1,"notice":event["notice"]}[self.policy]
            until = self.origin+168*MS if self.policy=="fixed" else event["due"]+20*MS
            if count and event["limit"]==self.origin+REVOKE and now<until:
                event["until"] = until
                self.waiting = event,args,site,delay
                self.targets = set(range(16,16+count))
                self.tick()
                return
        self.backend.submit(event,args,site,delay)
        self.tick()

    def tick(self):
        if self.waiting and (self.targets<=self.seen or clock()>=self.waiting[0]["until"]):
            self.backend.submit(*self.waiting)
            self.waiting = None

    def drain(self):
        self.tick()
        need(not self.waiting,"unreleased reservation")
        self.backend.drain()


def audit(case,row):
    t = row["begin"]
    events = row["events"]
    a = events[15]
    start = a["decision_ns"]
    need(a["notice"]==case["hint"] and a["due"]==t+case["arrivals"][15]
         and a["collected"]<=start<=a["enqueued"],"changed notice")
    count = 1 if case["mode"]=="fixed" else case["hint"] if case["mode"]=="notice" else 0
    until = t+168*MS if case["mode"]=="fixed" else a["due"]+20*MS
    held = count>0 and case["old"]=="revoke" and start<until
    need(a.get("until")== (until if held else None),"incorrect reservation")
    stats = Counter(reservations=int(held),adjacent_ns=a["finished"]-a["due"])
    if held:
        ahead = all((case["mode"]=="fixed" or i in case["priority"]) and events[i].get("enqueued",row["finish"])<a["enqueued"] for i in range(16,16+count))
        need(ahead or a["enqueued"]>=until,"early release")
        stats.update(reordered=int(ahead),timer_late=int(a["enqueued"]>until+MS),
                     wait_ns=a["enqueued"]-start)
    samples = row["samples"]
    need(len(samples)>=2 and row["probe"][1]<=samples[0][0]<=t and
         max(e["dispatch"] for e in events)<=samples[-1][-1]<=row["finish"],"sample coverage")
    intervals = []
    for x,y in zip(samples,samples[1:]):
        need(len(x)==len(y)==9 and all(type(v) is int and v>=0 for v in x+y)
             and x[0]<=x[-1]<=y[0]<=y[-1] and all(i<=j for i,j in zip(x,y)),"counter regression")
        if y[3]>x[3]:
            intervals.append((x[0],y[-1]))
        stats.update(samples=1,usage_us=y[1]-x[1],periods=y[2]-x[2],throttled=y[3]-x[3],
                     throttled_us=y[4]-x[4],driver_wait_ns=y[6]-x[6],sampling_ns=y[-1]-y[0])
    last = t
    for i,e in enumerate(events):
        if i!=15:
            need(not set(e).intersection(("decision_ns","notice","until","due")),"unexpected hint")
        if e["epoch"] is None:
            continue
        need(e["priority"]==(i in case["priority"]),"changed request class")
        rpc,sent,checked,returned,got = (e[k] for k in ("rpc","submitted","checked","returned","collected"))
        need(e["dispatch"]<=rpc<=checked and rpc<sent and max(sent,returned)<=got<=e.get("enqueued",e["consumed"])
             and e.get("lane","normal")=="normal","invalid RPC or extra writer")
        edge = max(sent,last)
        gap = max(0,checked-edge)
        stats.update(calls=1,submit_ns=sent-rpc,after_idle_ns=gap,collect_ns=got-returned)
        if gap>=10*MS:
            stats.update(long_idle=1,with_throttle=int(any(x<checked and y>edge for x,y in intervals)))
        last = returned
    return stats


def review(work,windows):
    strata = {}
    need(len(work)==len(windows),"incomplete comparison")
    for case,stats in zip(work,windows):
        strata.setdefault(case["stratum"],{}).setdefault(case["mode"],Counter()).update(stats)
    need(len(strata)==24 and all(group[m]["windows"]==2 for group in strata.values() for m in ARMS),
         "missing treatment")
    out = {}
    for arm in ARMS[1:]:
        reasons = []
        for label,group in strata.items():
            old,new = group["plain"],group[arm]
            for metric in ("priority_missed","ordinary_missed","posted_priority_late","posting_crossed","train_late"):
                if new[metric]>old[metric]:
                    reasons.append(label+"/"+metric)
            if new["timer_late"]:
                reasons.append(label+"/timer")
            if label.endswith("revoke/73") and label.split("/")[0] in ("near","late","burst","unannounced"):
                if new["priority_missed"]>=old["priority_missed"]:
                    reasons.append(label+"/no priority gain")
        out[arm] = dict(status="reject" if reasons else "review",reasons=reasons,restore="plain",release=False)
    return out


if __name__=="__main__":
    import json
    from pathlib import Path
    import sys
    Path("slot-seal.json").write_text(json.dumps(contract(*sys.argv[1:]),sort_keys=True)+"\n")
