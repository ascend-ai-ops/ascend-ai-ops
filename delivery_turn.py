"""One serial writer can wait briefly for the next protected batch before admission."""
from collections import Counter
from time import monotonic_ns as clock
from slot_protocol import MS
from slot_review import need

MARGIN = 50*MS
GRACE = 8*MS


def program(expanded):
    for scenario in range(1,17):
        if expanded and scenario in (6,14):
            for reverse in (False,True):
                for hold in ((True,False) if not reverse else (False,True)):
                    for enabled in ((False,True) if not reverse else (True,False)):
                        yield scenario,dict(turn=enabled,ms=73 if hold else 0,reverse=reverse)
        else:
            yield scenario,{}


class Turn:
    def __init__(self,backend,origin):
        self.backend = backend
        self.origin = origin
        self.waiting = None
        self.seen = set()

    def tick(self,final=False):
        if self.waiting is None:
            return
        event,args,site,delay = self.waiting
        if event["index"]+1 in self.seen or clock()>=event["turn_until"]:
            self.waiting = None
            self.backend.submit(event,args,site,delay)
        elif final:
            # No successor result is in flight. Release before shutting down.
            self.waiting = None
            event["no_result"] = True
            self.backend.submit(event,args,site,delay)

    def submit(self,event,args,site,delay):
        index = event["index"]
        limit = event["limit"]
        eta = self.origin+(index+1)*10*MS
        start = clock()
        self.seen.add(index)
        if (index<63 and index%16==15 and limit is not None and 0<limit-eta<=MARGIN
                and start<eta+GRACE and index+1 not in self.seen):
            need(self.waiting is None,"nested wait")
            event.update(turn_start=start,turn_until=min(limit,eta+GRACE))
            self.waiting = event,args,site,delay
        else:
            self.backend.submit(event,args,site,delay)
        self.tick()

    def drain(self):
        self.tick(True)
        self.backend.drain()


def verify_turn(case,row):
    events = row["events"]
    spent = Counter()
    for i,event in enumerate(events):
        if "turn_start" not in event:
            need("turn_until" not in event and "no_result" not in event,"unexpected reservation")
            continue
        eta = row["begin"]+10*(i+1)*MS
        need(case.get("turn") is True and case["mode"]=="shared" and i%16==15 and i<63
             and 0<event["limit"]-eta<=MARGIN and event["returned"]<=event["turn_start"]<eta+GRACE
             and event["turn_until"]==min(event["limit"],eta+GRACE),"invalid local hold")
        other = events[i+1]
        released = event["enqueued"]
        scheduled = "enqueued" in other and event["turn_start"]<=other["enqueued"]<=released
        need(released>=event["turn_start"] and
             (scheduled or released>=event["turn_until"] or
              (event.get("no_result") is True and not other.get("answer"))),"premature admission")
        spent["waits"] += 1
        spent["reordered"] += int(scheduled)
        spent["timer_late"] += int(released>event["turn_until"]+MS)
        spent["hold_ns"] += released-event["turn_start"]
    if "turn" in case:
        need(case["mode"]=="shared" and all(e.get("lane","normal")=="normal" for e in events),
             "secondary in restricted window")
    return spent


def compare_turn(work,rows,stats):
    groups,twins = {},{}
    for task,row,counts in zip(work,rows,stats):
        if "turn" not in task:
            continue
        scenario = "expired" if task["epoch"]==6 else "busy"
        label = scenario+("/slow" if task["ms"] else "/clear")
        key = label,task["reverse"]
        twins.setdefault(key,[]).append((task["turn"],row["training"]["result"]))
        arm = "turn" if task["turn"] else "shared"
        costs = groups.setdefault(label,{}).setdefault(arm,Counter())
        costs.update(counts)
    need(len(twins)==8,"incomplete restricted trial")
    for (_,reverse),pair in twins.items():
        need([e[0] for e in pair]==[reverse,not reverse] and pair[0][1]==pair[1][1],"unmatched reversal")
    reasons = []
    for label,group in groups.items():
        old,new = group["shared"],group["turn"]
        if new["reordered"]!=2:
            reasons.append(label+"/no exposure")
        for metric in ("priority_missed","posted_priority_late","posting_crossed","train_late","timer_late"):
            if new[metric]:
                reasons.append(label+"/"+metric)
        if new["ordinary_missed"]>old["ordinary_missed"]:
            reasons.append(label+"/ordinary")
        if label.endswith("slow") and new["priority_missed"]>=old["priority_missed"]:
            reasons.append(label+"/no protected gain")
        if new["unserved"]+new["late"]>old["unserved"]+old["late"]:
            reasons.append(label+"/total")
    return dict(groups=groups,reasons=reasons,status="reject" if reasons else "review",release=False)
