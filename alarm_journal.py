"""Single-host order-scoped alarm dispatch. A replacement reads committed work before retrying."""
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from time import monotonic_ns
from uuid import uuid4

from alarm_reserve import alarms

PAIR = [r[0] for r in alarms()]
PHASES = ("busy","other_free","moving","resumed","expired","revoked")
AGE = 250_000_000
TTL = 5_000_000_000


def packed(value):
    return json.dumps(value,sort_keys=True,allow_nan=False,separators=(",",":"))


def create(path,scope):
    Path(path).touch(exist_ok=False)
    with closing(sqlite3.connect(path)) as db,db:
        db.executescript("""
        CREATE TABLE binding(scope TEXT,last_ns INTEGER);
        CREATE TABLE requests(phase TEXT PRIMARY KEY,nonce TEXT UNIQUE,seen INTEGER,
                              grant_ns INTEGER,state TEXT,receipt TEXT);
        CREATE TABLE trail(body TEXT);
        """)
        db.execute("INSERT INTO binding VALUES(?,?)",(packed(scope),monotonic_ns()))


def connect(path):
    return sqlite3.connect(Path(path).resolve().as_uri()+"?mode=rw",uri=True,timeout=2)


def begin_observed(db,seen):
    retries = 0
    # Competing slices yield for 5 ms. Only retry lock acquisition, never a dispatch.
    db.execute("PRAGMA busy_timeout=2")
    try:
        while monotonic_ns()-seen<AGE:
            try:
                db.execute("BEGIN IMMEDIATE")
                return retries
            except sqlite3.OperationalError as exc:
                if exc.sqlite_errorcode!=sqlite3.SQLITE_BUSY:
                    raise
                retries += 1
    finally:
        db.execute("PRAGMA busy_timeout=2000")
    # Preserve the normal journal entry even when the observation is already stale.
    db.execute("BEGIN IMMEDIATE")
    return retries


def operate(path,scope,phase,nonce,seen,op,receipt=None):
    with closing(connect(path)) as db,db:
        db.execute("PRAGMA synchronous=FULL")
        trial = os.environ.get("METER_WAIT")
        if trial and (trial not in ("short","default") or os.environ.get("METER_LAYOUT")!="sliced"):
            raise ValueError("unknown meter wait experiment")
        trace = None
        if op=="finish" and phase=="other_free" and os.environ.get("METER_LAYOUT"):
            from meter_overlap import begin_finish
            begin_finish(db,nonce)
        elif (op in ("reserve","claim") and os.environ.get("METER_LAYOUT")=="sliced"
              and type(seen)==int and 0<seen<=monotonic_ns()):
            attempt = monotonic_ns()
            if trial=="default":
                db.execute("BEGIN IMMEDIATE")
                retries = 0
            else:
                retries = begin_observed(db,seen)
            if trial:
                trace = (attempt,monotonic_ns(),retries)
        else:
            db.execute("BEGIN IMMEDIATE")
        bound,last = db.execute("SELECT * FROM binding").fetchone()
        at = monotonic_ns()
        if (bound!=packed(scope) or at<=last or phase not in PHASES or not nonce
                or type(seen)!=int or not 0<seen<=at):
            raise ValueError("unknown order, observation or clock")
        db.execute("UPDATE binding SET last_ns=?",(at,))
        record = db.execute("SELECT nonce,seen,grant_ns,state,receipt FROM requests WHERE phase=?",(phase,)).fetchone()
        result = "refused"
        answer = None
        if op=="reserve":
            if record:
                result = "duplicate"
            elif db.execute("SELECT 1 FROM requests WHERE nonce=?",(nonce,)).fetchone():
                result = "reused"
            elif at-seen>=AGE:
                result = "expired"
            else:
                db.execute("INSERT INTO requests VALUES(?,?,?,?,'reserved',NULL)",(phase,nonce,seen,at))
                result = "reserved"
        elif record and record[:2]==(nonce,seen):
            _,_,grant,state,stored = record
            if op=="lookup":
                result = "resolved" if stored else ("uncertain" if state=="claimed" else state)
                answer = json.loads(stored) if stored else None
            elif op=="withdraw" and state=="reserved":
                result = "revoked"
            elif op=="claim":
                if state=="reserved":
                    result = "expired" if at-seen>=AGE or at-grant>=TTL else "claimed"
                    if result=="claimed" and phase not in PHASES[:4]:
                        result = "refused"
                elif state in ("revoked","expired"):
                    result = state
                else:
                    result = "duplicate"
            elif op=="finish" and state=="claimed":
                if (type(receipt)==dict and set(receipt)=={"end","ids"} and packed(receipt["ids"])==packed(PAIR)
                        and type(receipt["end"])==int and last<receipt["end"]<=at<grant+TTL):
                    result,answer = "completed",receipt
            if op!="lookup" and result in ("revoked","expired","claimed","completed"):
                db.execute("UPDATE requests SET state=?,receipt=? WHERE phase=?",
                           (result,packed(answer) if answer else None,phase))
        event = dict(pid=os.getpid(),at=at,op=op,phase=phase,nonce=nonce,seen=seen,
                     outcome=result,receipt=answer)
        if trace:
            db.execute("INSERT INTO wait_clock VALUES(?,?,?,?,?,?,?)",(trial,nonce,op,at,*trace))
        db.execute("INSERT INTO trail VALUES(?)",(packed(event),))
    return event


def read(path):
    with closing(connect(path)) as db:
        scope, = db.execute("SELECT scope FROM binding").fetchone()
        return dict(scope=json.loads(scope),
                    events=[json.loads(row[0]) for row in db.execute("SELECT body FROM trail ORDER BY rowid")],
                    entries=[list(row[:3])+[json.loads(row[3]) if row[3] else None] for row in
                             db.execute("SELECT phase,nonce,state,receipt FROM requests ORDER BY rowid")])


def serve(path):
    print("ready",flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        drop = request.pop("drop")
        event = operate(path,**request)
        if drop and event["outcome"]=="completed":
            os._exit(75)  # The SQLite transaction is already durable. No RPC response.
        print(packed(event),flush=True)


class Dispatch:
    def __init__(self,path,scope):
        self.path,self.scope = path,scope
        self.exits = []
        self.launch()

    def launch(self):
        self.child = subprocess.Popen([sys.executable,"-B",str(Path(__file__).resolve()),self.path],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
        if self.child.stdout.readline().strip()!="ready":
            raise RuntimeError("dispatch process unavailable")

    def stop(self):
        self.child.stdin.close()
        code = self.child.wait(timeout=5)
        self.child.stdout.close()
        self.exits.append([self.child.pid,code])
        return code

    def ask(self,key,op,receipt=None,drop=False):
        phase,nonce,seen = key
        body = dict(scope=self.scope,phase=phase,nonce=nonce,seen=seen,op=op,receipt=receipt,drop=drop)
        self.child.stdin.write(packed(body)+"\n")
        self.child.stdin.flush()
        response = self.child.stdout.readline()
        if not response:
            code = self.stop()
            if not drop or op!="finish" or code!=75:
                raise RuntimeError("indeterminate dispatch")
            self.launch()
            return self.ask(key,"lookup")
        return json.loads(response)

    def complete(self,key,end,ids):
        fault = key[0]=="other_free"
        receipt = dict(end=end,ids=ids)
        event = self.ask(key,"finish",receipt,drop=fault)
        expected = "resolved" if fault else "completed"
        if event["outcome"]!=expected or event["receipt"]!=receipt:
            raise RuntimeError("no confirmed receipt")
        if self.ask(key,"claim")["outcome"]!="duplicate":
            raise RuntimeError("replayed alarm")
        if fault:
            renewed = (key[0],uuid4().hex,monotonic_ns())
            if self.ask(renewed,"reserve")["outcome"]!="duplicate":
                raise RuntimeError("reissued alarm")
        return event["receipt"]


if __name__=="__main__":
    serve(sys.argv[1])
