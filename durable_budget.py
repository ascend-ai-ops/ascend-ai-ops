"""A single-host, single-order budget. Replay immutable decisions under the SQLite writer lock."""
from contextlib import contextmanager, closing
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic_ns

from delivery_book import existing
from journey_budget import Controller, ensure
from journey_ledger import canonical


def boot():
    if sys.platform=="darwin":
        return subprocess.check_output(["sysctl","-n","kern.boottime"],text=True).split("}")[0]
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def fingerprint(value):
    return sha256(canonical(value).encode()).hexdigest()


def install(path,lines,start,prefix):
    with closing(existing(path)) as db,db:
        db.execute("BEGIN IMMEDIATE")
        ensure(db.execute("SELECT body FROM contract").fetchall()==[(canonical(lines),)],"wrong contract")
        db.execute("""CREATE TABLE limits(id INTEGER PRIMARY KEY CHECK(id=1),
                   contract TEXT, boot TEXT, start INTEGER, prefix TEXT, count INTEGER)""")
        db.execute("INSERT INTO limits VALUES(1,?,?,?,?,0)",(fingerprint(lines),boot(),start,prefix))
        db.execute("""CREATE TABLE slots(n INTEGER PRIMARY KEY,intent TEXT UNIQUE NOT NULL,
                   owner INTEGER,pre TEXT,done TEXT)""")
        db.execute("""CREATE TABLE reload(id INTEGER PRIMARY KEY CHECK(id=1),
                   owner INTEGER,challenge TEXT,decision TEXT,proof TEXT)""")


def settlement_event(item,preview,receipt,ledger):
    """Validate both sides of a pending read without consuming its reservation."""
    ensure(preview["reply"] is None,"preview contains response")
    if preview["armed"]:
        ensure(receipt and receipt["intent"]==item,"missing or unrelated customer receipt")
        reply = receipt["reply"]
    else:
        ensure(receipt is None,"unexpected read")
        reply = None
    event = dict(preview,reply=reply)
    side = event["first"]["decision"]["route"]
    seq = 2*item["n"]-1
    if side:
        grants = [g for g in ledger["grants"] if g[0]==seq]
        ticks = [t for n,_,t in ledger["trace"] if n==seq]
        first,last = event["first"],event["last"]
        deadline = first["start"]+10_000_000_000
        if preview["armed"]:
            deadline = min(deadline,last["start"]+5_000_000_000)
        ensure(len(grants)==1 and grants[0][2]==deadline and len(ticks)>=2 and
               first["end"]<ticks[0]<last["start"] and last["end"]<ticks[1]
               and ticks==sorted(set(ticks)) and ticks[-1]<deadline,"endpoint clock")
    return event


class State:
    def __init__(self,db,run):
        self.db = db
        lines = json.loads(db.execute("SELECT body FROM contract").fetchone()[0])
        identity,host,start,self.prefix,count = db.execute(
            "SELECT contract,boot,start,prefix,count FROM limits WHERE id=1").fetchone()
        ensure(host==boot() and identity==fingerprint(lines) and all(x["run"]==run for x in lines),
               "order or clock changed")
        self.c = Controller(lines,start)
        self.pending = None
        self.events = []
        self.entries = []
        for n,raw,owner,pre,done in db.execute("SELECT * FROM slots ORDER BY n"):
            ensure(n==self.c.count+1 and not self.pending,"slot history")
            item = json.loads(raw)
            line = lines[self.c.index]
            ensure(item["event"]==line["event"] and item["n"]==n,"event changed")
            self.c.admit(line,item["epoch"],item["allowed"],item["tick"])
            preview = json.loads(pre) if pre else None
            ensure(not pre or owner,"orphaned observation")
            if done:
                ensure(pre,"orphaned result")
                evidence = json.loads(done)
                self.apply(item,preview,evidence["receipt"],evidence["ledger"])
            else:
                self.pending = (item,owner,preview)
            self.entries.append(dict(intent=item,owner=owner,preview=fingerprint(preview) if pre else None,
                                     evidence=fingerprint(json.loads(done)) if done else None))
        ensure(self.c.count==count,"missing budget history")
        self.reload = db.execute("SELECT owner,challenge,decision,proof FROM reload WHERE id=1").fetchone()

    def apply(self,item,preview,receipt,ledger):
        event = settlement_event(item,preview,receipt,ledger)
        action = self.c.finish(event,ledger,self.prefix)
        self.events.append(event)
        return action

    def status(self):
        c = self.c
        phase,held = "idle",0
        if self.pending:
            item,owner,preview = self.pending
            phase = "observed" if preview else "dispatched" if owner else "reserved"
            held = c.lines[c.index]["size"] if item["allowed"] else 0
        return dict(count=c.count,step_count=c.step_count,completed=c.index,held=held,
                    available=c.balance-held,phase=phase,floor=c.floor,
                    restore_left=0 if self.reload else c.retries)

    def reserve(self,n,event,epoch,allowed,now):
        c = self.c
        ensure(not self.pending and n==c.count+1 and c.index<len(c.lines),"stale reservation")
        line = c.lines[c.index]
        ensure(event==line["event"],"wrong publication")
        c.admit(line,epoch,allowed,now)
        item = dict(n=n,event=event,epoch=epoch,allowed=allowed,tick=now)
        self.db.execute("INSERT INTO slots(n,intent) VALUES(?,?)",(n,canonical(item)))
        self.db.execute("UPDATE limits SET count=? WHERE id=1",(n,))
        return item

    def claim(self,item,pid):
        ensure(self.pending and self.pending==(item,None,None),"already dispatched")
        ensure(item["tick"]<=monotonic_ns()<self.c.start+90_000_000_000,"stale dispatch")
        ensure(self.db.execute("UPDATE slots SET owner=? WHERE n=? AND owner IS NULL",
                               (pid,item["n"])).rowcount==1,"lost claim")

    def observe(self,item,pid,event):
        ensure(self.pending==(item,pid,None) and pid and event["reply"] is None
               and event["step"]==self.c.index+1 and event["first"]["seq"]==item["n"]*2-1,
               "observation mismatch")
        self.db.execute("UPDATE slots SET pre=? WHERE n=?",(canonical(event),item["n"]))

    def settle(self,item,receipt,ledger):
        ensure(self.pending and self.pending[0]==item and self.pending[2],"unknown dispatch")
        result = self.apply(item,self.pending[2],receipt,ledger)
        self.db.execute("UPDATE slots SET done=? WHERE n=?",
                        (canonical(dict(receipt=receipt,ledger=ledger)),item["n"]))
        return result

    def claim_restore(self,pid,challenge):
        ensure(not self.reload and not self.pending and self.c.index==len(self.c.lines),"restore consumed")
        ensure(self.db.execute("SELECT challenge FROM reviews WHERE stage=5").fetchone()==(challenge,),
               "wrong review round")
        stage,raw = self.db.execute("SELECT stage,body FROM snapshots ORDER BY stage DESC LIMIT 1").fetchone()
        ensure(stage==4,"review not pending")
        decision = self.c.retry_restore(*json.loads(raw))
        self.db.execute("INSERT INTO reload VALUES(1,?,?,?,NULL)",(pid,challenge,canonical(decision)))

    def record_restore(self,pid,proof):
        ensure(self.reload and self.reload[0]==pid and self.reload[3] is None and len(proof)==3
               and all(p["binding"]["challenge"]==self.reload[1] for p in proof),"wrong recovery owner")
        self.db.execute("UPDATE reload SET proof=? WHERE id=1",(canonical(proof),))


@contextmanager
def transaction(path,run):
    with closing(existing(path)) as db,db:
        db.execute("PRAGMA synchronous=FULL")
        db.execute("BEGIN IMMEDIATE")
        yield State(db,run)
