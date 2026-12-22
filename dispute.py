"""Lab-only append-only adjustments for one pinned disputed batch."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from gateway_audit import check_gateway, receipt, DIGESTS
from restart_audit import reconcile, read_restart, RUN
from usage_audit import audit_usage


def source():
    sha=json.loads(Path(__file__).with_name("platform.lock.json").read_text())["repositories"]["ascend-serving"]["commit"]
    proxy, restart, usage=receipt("proxy"),read_restart(),receipt("settlement")
    check_gateway(proxy,sha)
    reconcile(restart,proxy,sha)
    finding=audit_usage(usage,restart,sha)
    if finding["invoice"]!="hold" or len(finding["disputed"])!=1:
        raise ValueError("unexpected batch")
    trace,=finding["disputed"]
    original,=[r for r in usage["proof"] if r[0]==trace]
    return (RUN,DIGESTS["settlement"],trace,original[1],usage["freeze"][-1][0]),usage["usage"]


def initialize(path):
    scope,rows=source()
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
        CREATE TABLE batch(run,digest,trace,ticket,epoch);
        CREATE TABLE original(trace TEXT PRIMARY KEY, ticket TEXT UNIQUE, units INTEGER);
        CREATE TABLE events(seq INTEGER PRIMARY KEY,actor,action,version,outcome);
        CREATE TABLE adjustments(trace TEXT PRIMARY KEY REFERENCES original(trace),
            version INTEGER UNIQUE, units INTEGER CHECK(units=-1));
        """)
        with db:
            db.execute("INSERT INTO batch VALUES(?,?,?,?,?)",scope)
            db.executemany("INSERT INTO original VALUES(?,?,?)",
                           [("loss/"+rid,json.loads(proof)[1],units) for rid,units,proof in rows])
    return scope


def decide(db,scope,actor,action,version):
    """Caller owns the write transaction. Principals are fixtures, not authenticated users."""
    if not db.in_transaction:
        raise ValueError("missing transaction")
    if (type(version) is not int or version<1 or version>2**63-1 or len(scope)!=5
            or type(scope[4]) is not int or tuple(scope)!=db.execute("SELECT * FROM batch").fetchone()):
        return "invalid"
    trace,ticket=scope[2:4]
    if db.execute("SELECT ticket,units FROM original WHERE trace=?",(trace,)).fetchone()!=(ticket,1):
        raise ValueError("wrong original")
    prior=db.execute("""SELECT action,version FROM events WHERE outcome='accepted'
                        ORDER BY seq DESC LIMIT 1""").fetchone()
    roles={"approve":"reviewer","revoke":"reviewer","apply":"executor"}
    result="denied"
    if roles.get(action)==actor and actor in ("reviewer","executor"):
        if prior and prior[0]=="apply":
            result="closed"
        elif action=="approve":
            if (not prior and version==1) or prior==("revoke",version-1):
                result="accepted"
        elif prior==("approve",version):
            if action=="apply":
                db.execute("INSERT INTO adjustments VALUES(?,?,-1)",(trace,version))
            result="accepted"
    db.execute("INSERT INTO events(actor,action,version,outcome) VALUES(?,?,?,?)",
               (actor,action,version,result))
    return result


def submit(path,*args):
    with closing(sqlite3.connect(path,timeout=15)) as db, db:
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("BEGIN IMMEDIATE")
        return decide(db,*args)


def snapshot(path):
    with closing(sqlite3.connect(path)) as db:
        db.execute("BEGIN")
        return {name:[list(r) for r in db.execute(f"SELECT * FROM {name} ORDER BY rowid")]
                for name in ("batch","original","events","adjustments")}
