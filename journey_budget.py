"""Single-order, in-memory recovery controller. Missing evidence never releases a retry."""
from hashlib import sha256

from journey_ledger import consistent
from site_window import compatible


class Stop(PermissionError):
    pass


def ensure(ok,reason):
    if not ok:
        raise Stop(reason)


class Controller:
    step_windows = 4
    transfer_ns = 90_000_000_000

    def __init__(self,lines,start,*,extra=None,windows=8,restore_retries=1):
        self.lines = lines
        self.start = start
        self.windows = windows
        self.retries = restore_retries
        self.cap = sum(x["size"] for x in lines)+(max(x["size"] for x in lines) if extra is None else extra)
        self.balance = self.cap
        self.index = 0
        self.count = self.step_count = 0
        self.floor = 0
        self.epoch = 0
        self.pending = None
        self.history = []
        self.stopped = False

    @property
    def undelivered_bytes(self):
        return sum(line["size"] for line in self.lines[self.index:])

    def admit(self,line,epoch,allowed,now):
        ensure(not self.stopped and self.pending is None and self.index<len(self.lines)
               and line==self.lines[self.index],"order or outstanding attempt")
        ensure(type(allowed)==bool and type(epoch)==int and epoch>=self.epoch and epoch>0,"authority")
        ensure(not allowed or epoch>self.floor,"fresh authorization required")
        ensure(0<=now-self.start<self.transfer_ns and self.count<self.windows and self.step_count<self.step_windows,
               "observation budget")
        # A retry may not spend the bytes required to deliver the remaining checkpoints.
        ensure(not allowed or self.balance>=self.undelivered_bytes,
               "reserved payload budget")
        self.epoch = epoch
        self.count += 1
        self.step_count += 1
        self.pending = (line,allowed,now)

    def finish(self,event,ledger,prefix):
        ensure(self.pending is not None and not self.stopped,"no outstanding window")
        self.stopped = True
        line,allowed,now = self.pending
        first,last = event["first"],event["last"]
        seq = 2*self.count-1
        ensure(event["step"]==line["step"] and first["seq"]==seq and last["seq"]==seq+1
               and first["allowed"] is allowed and last["allowed"] is allowed
               and now<=first["start"]<last["end"]<self.start+self.transfer_ns,"window mismatch")
        action,_,debit,delivered = self.transfer_result(line,self.index,event,ledger,prefix)
        if action=="await_authority":
            self.floor = self.epoch
        if action=="advance":
            self.index += 1
            self.step_count = 0
        self.balance -= debit
        self.pending = None
        self.history.append(dict(seq=seq,step=line["step"],epoch=self.epoch,action=action,
                                 debit=debit,observed_bytes=delivered,left=self.balance))
        self.stopped = False
        return action

    @staticmethod
    def transfer_result(line,index,event,ledger,prefix):
        """Classify one receipt without granting a retry or changing any budget."""
        first,last = event["first"],event["last"]
        seq,allowed = first["seq"],first["allowed"]
        side = first["decision"]["route"]
        grants = [g for g in ledger["grants"] if g[0]==seq]
        marks = [m for n,m,_ in ledger["trace"] if n==seq]
        reply = event["reply"]
        armed = event["armed"]
        ensure(armed is compatible(first,last),"unconfirmed route")
        state = None
        if side:
            ensure(len(grants)==1 and grants[0][1]==line["digest"],"grant mismatch")
            state = grants[0][3]
        else:
            ensure(not grants and not marks,"unplanned grant")
        debit = delivered = 0
        if not allowed:
            ensure(side is None and not armed and reply is None,"manual hold bypass")
            action = "await_authority"
        elif not armed:
            ensure(reply is None and (not side or (state=="cancelled" and marks==["reserve","cancel"])),
                   "unresolved cancellation")
            action = "reprobe" if last["decision"]["route"] else "await_observation"
        else:
            ensure(reply is not None,"unknown result")
            code = reply["status"]
            stored = reply["orders"][index]
            ensure(stored["seq"]==line["step"] and stored["tracking"]==line["name"]
                   and stored["expected"]==line["digest"] and stored["size"]==line["size"],
                   "receiver identity")
            if code==403:
                ensure(state=="cancelled" and marks==["reserve","arm","cancel","revoked"]
                       and reply["size"]==0 and reply["repeat"] is None
                       and reply["object"]==sha256(b"").hexdigest() and stored["stored"] is None,
                       "revocation evidence")
                action = "await_authority"
            else:
                ensure(state=="used" and marks==["reserve","arm","served","duplicate"]
                       and reply["repeat"]==409,"ambiguous consumption")
                debit = line["size"]
                delivered = reply["size"]
                if code==0:
                    ensure(0<delivered<debit and reply["object"]==prefix and stored["stored"] is None,
                           "unknown partial transfer")
                    action = "reissue"
                else:
                    ensure(code==200 and delivered==debit and reply["object"]==line["digest"] and
                           stored["stored"]==dict(tracking=line["name"],size=debit,object=line["digest"]),
                           "no verified receiver copy")
                    action = "advance"
        return action,state,debit,delivered

    def retry_restore(self,orders,proofs):
        ensure(not self.stopped and self.pending is None and self.index==len(self.lines)
               and self.retries>0 and len(orders)==len(proofs)==len(self.lines),"review budget")
        failed = []
        for line,order,p in zip(self.lines,orders,proofs):
            if consistent(line,order,p):
                continue
            # Only a diagnosed RNG cursor error can be retried from the same read-only files.
            pair = p.get("random_probe",[])
            ensure(p.get("fields")==dict(model=True,version=True,adam=True,rng=False)
                   and len(pair)==2 and pair[0]!=pair[1] and
                   consistent(line,order,dict(p,fields=dict(p["fields"],rng=True))),
                   "manual review required")
            failed.append(line["step"])
        ensure(len(failed)==1,"unexpected scope of restore failure")
        self.retries -= 1
        return dict(action="clean_restore",failed=failed,left=self.retries)
