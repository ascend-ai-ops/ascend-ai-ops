"""A window-scoped lab policy. It never grants model access or changes a tenant's quota."""
from collections import Counter
import json
from pathlib import Path
import sys

from delivery_turn import program,MARGIN,GRACE
from delivery_pressure import confirmed_contract
from handoff_contract import MS
from slot_protocol import sha
from slot_review import need


# Actions are control-plane fixtures. The policy only receives collected observations,
# manual commands and named continuity permits, never the fault script itself.
STEPS = (
    ("up",None,None),("up",None,None),
    ("down","one",None),("down","one",None),("down","withdraw",None),("down","expired",None),
    ("up",None,None),("down",None,None),
    ("up",None,None),("up",None,[1,"pin-priority"]),("up",None,[1,"auto"]),
    ("up",None,[2,"auto"]),("up",None,None),("busy",None,None),
    ("up",None,None),("up",None,None),
)
TTL = 3_000*MS
BACKUP_TTL = 200*MS
MIN_BYTES = 32*1024**2
NAMES = ("epoch","free","space","prior","token")


def contract(commit,run):
    return dict(confirmed_contract(commit,run),modes=["routing"],copies=1,
                steering=json.loads(json.dumps(STEPS)),ttl=TTL,reserve_ttl=BACKUP_TTL,
                min_bytes=MIN_BYTES,scope="one-cpu-lab-window",streak=2)


def turn_contract(commit,run):
    return dict(contract(commit,run),steering=[list(STEPS[i-1]) for i,_ in program(True)],
                margin=MARGIN,grace=GRACE,restricted=True)


def task(n,mode):
    approval,old = (("prompt","retain"),("issue_late","revoke"),("deliver_late","retain"),
                    ("prompt","revoke"))[(n-1)%4]
    return dict(approval=approval,old=old,train=97*MS,site="writer" if n%2 else "flush",
                stratum="live",mode=mode,at=15,ms=73,epoch=n)


def prior(row):
    if not row:
        return 0
    return sum(e["state"]=="accept" and e["accounted"]<=row["begin"]+(10*e["index"]+25)*MS
               for e in row["events"])


def readings(epoch,probe):
    return dict(epoch=epoch,free=probe["free"],space=probe["space"],prior=probe["prior"],
                token=int(sha(probe)[:12],16))


class Gate:
    def __init__(self,order):
        self.order = order
        self.sequence = 0
        self.last = 0
        self.manual = False
        self.spent = set()
        self.permits = {sha([order,name]) for _,name,_ in STEPS if name}
        self.streak = 0
        self.mount = None

    def apply(self,n,frame,now):
        need(n==self.last+1 and frame["order"]==self.order and frame["epoch"]==n,"stale admission")
        self.last = n
        cmd = frame["command"]
        applied = False
        if cmd and cmd[0]==self.sequence+1 and cmd[1] in ("pin-priority","auto"):
            self.sequence = cmd[0]
            self.manual = cmd[1]=="pin-priority"
            self.streak = 0
            applied = True
        probe = frame["probe"]
        current = (frame["up"]==1 and frame["observed"]==readings(n,probe)
                   and 0<=now-probe["at"]<TTL)
        good = (probe["scope"]==sha([self.order,n]) and probe["free"]==1 and probe["space"]>=MIN_BYTES and probe["mtu"]>0
                and probe["fs"]==probe["partitions"][0]==probe["partitions"][1])
        if current and good:
            self.streak = self.streak+1 if self.mount==probe["fs"] else 1
            self.mount = probe["fs"]
        else:
            self.streak = 0
        fallback = frame.get("fallback")
        mode,reason = "shared","baseline"
        if self.manual:
            mode,reason = ("dedicated","manual") if good and current else ("shared","manual-degraded")
        elif not good:
            reason = "no-headroom"
        elif not current:
            reason = "unobserved"
            if frame["up"]==0 and fallback and 0<=now-probe["at"]<TTL:
                token = fallback["permit"]
                if token in self.spent:
                    reason = "spent"
                elif fallback["withdrawn"]:
                    reason = "withdrawn"
                elif not 0<=now-fallback["at"]<BACKUP_TTL:
                    reason = "expired"
                elif (token in self.permits and
                      fallback["challenge"]==sha([self.order,n,probe]) and fallback["match"] is True):
                    self.spent.add(token)
                    mode,reason = "adaptive","reserve"
        elif self.streak<2:
            reason = "recovering"
        elif probe["prior"]<32:
            mode,reason = "adaptive","protect"
        else:
            mode,reason = "borrow","trial"
        return dict(mode=mode,reason=reason,streak=self.streak,applied=applied,
                    sequence=self.sequence,manual=self.manual,spent=len(self.spent),release=False)


def audit_frames(source,bound,expanded=False):
    rows = source["records"]
    timeline = list(program(expanded))
    need(len(rows)==len(timeline),"missing observation")
    policy = Gate(bound)
    work,counts = [],Counter()
    previous = None
    failures = 0
    for n,((scenario,variation),row) in enumerate(zip(timeline,rows),1):
        fault,name,cmd = STEPS[scenario-1]
        f = row["frame"]
        probe = f["probe"]
        up = int(fault!="down")
        need(f["command"]==cmd and f["up"]==up and
             f["observed"]==(readings(n,probe) if up else {}) and
             (previous["finish"] if previous else 0)<probe["at"]<=f["received"]<=f["used"]<row["begin"]
             and row["begin"]-probe["at"]<TTL,"monitor envelope")
        need(probe["free"]==int(fault!="busy") and probe["space"]>=MIN_BYTES
             and probe["prior"]==prior(previous) and probe["mtu"]>0
             and len(probe["partitions"])==2 and probe["partitions"]==[probe["fs"]]*2
             and probe["scope"]==sha([bound,n]),"resource proof")
        need(f["failures"]>=failures+int(not up),"scrape evidence")
        failures = f["failures"]
        fallback = f["fallback"]
        need(bool(name)==(fallback is not None),"backup scope")
        if name:
            need(fallback["permit"]==sha([bound,name]) and fallback["withdrawn"]==(name=="withdraw")
                 and fallback["challenge"]==sha([bound,n,probe]) and fallback["match"] is True
                 and fallback["replies"]==[[fallback["challenge"],w[0],w[1]] for w in source["workers"]]
                 and fallback["workers"]==[worker[0] for worker in source["workers"]]
                 and f["received"]<=fallback["at"]<=fallback["returned"]<=f["used"]
                 and (row["begin"]-fallback["at"]<BACKUP_TTL if name!="expired"
                      else f["used"]-fallback["at"]>=BACKUP_TTL),"backup receipt")
        decision = policy.apply(n,f,f["used"])
        need(decision==row["routing"],"policy replay")
        counts[decision["reason"]] += 1
        work.append(dict(task(scenario,decision["mode"]),**variation))
        previous = row
    count = 8 if expanded else 1
    need(counts["manual"]==2 and counts["reserve"]==counts["withdrawn"]==
         counts["spent"]==counts["unobserved"]==1 and counts["recovering"]==5
         and counts["expired"]==counts["no-headroom"]==count
         and counts["trial"]+counts["protect"]==3,"missing transition")
    return work,counts


if __name__=="__main__":
    rule = turn_contract if sys.argv[3:]==["turn"] else contract
    Path("slot-seal.json").write_text(json.dumps(rule(*sys.argv[1:3]),sort_keys=True)+"\n")
