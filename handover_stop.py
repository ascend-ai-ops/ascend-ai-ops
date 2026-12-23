"""One order, one operator request. Hold receipt and project state are separate SQLite files."""
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import sys
from time import monotonic_ns as now

from assistant_drill import Desk
from lease_ledger import SCOPE


def install(root,desk,run):
    path = Path(root)/"operator.db"
    if not run or desk.snapshot(SCOPE)!=("v1",1,"auto",1,0):
        raise PermissionError("expected a new automatic project")
    path.touch(exist_ok=False)
    with closing(sqlite3.connect(path)) as db,db:
        db.execute("""CREATE TABLE intent(tenant TEXT,project TEXT,run TEXT,phase TEXT,
                   PRIMARY KEY(tenant,project))""")
        db.execute("INSERT INTO intent VALUES(?,?,?,'open')",(*SCOPE,run))
    with desk.control as db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE bound_stop(tenant TEXT,project TEXT,run TEXT,PRIMARY KEY(tenant,project))")
        db.execute("INSERT INTO bound_stop VALUES(?,?,?)",(*SCOPE,run))
    attach(desk.control,root)


def attach(db,root):
    path = Path(root)/"operator.db"
    if not path.is_file():
        raise PermissionError("missing operator record")
    db.execute("ATTACH DATABASE ? AS operator",(str(path),))
    for name in ("main","operator"):
        if db.execute("PRAGMA "+name+".journal_mode").fetchone()!=("delete",):
            raise PermissionError("requires local rollback journals")
        db.execute("PRAGMA "+name+".synchronous=FULL")


def permitted(db,scope,epoch):
    # BEGIN IMMEDIATE on the attached connection locks both files through commit.
    run = db.execute("SELECT run FROM bound_stop WHERE tenant=? AND project=?",scope).fetchone()
    if not run:
        if tuple(scope)==SCOPE:
            raise PermissionError("missing order binding")
        return
    if "operator" not in {r[1] for r in db.execute("PRAGMA database_list")}:
        raise PermissionError("connection predates binding")
    row = db.execute("SELECT phase FROM operator.intent WHERE tenant=? AND project=? AND run=?",
                     (*scope,*run)).fetchone()
    if not (row==("open",) and epoch==1 or row==("reviewed",) and epoch>=4):
        raise PermissionError("operator hold or missing decision")


def request(root,run):
    path = (Path(root)/"operator.db").resolve().as_uri()+"?mode=rw"
    with closing(sqlite3.connect(path,uri=True)) as db,db:
        db.execute("BEGIN IMMEDIATE")
        key = (*SCOPE,run)
        if db.execute("""UPDATE intent SET phase='held'
                      WHERE tenant=? AND project=? AND run=? AND phase='open'""",key).rowcount:
            return "held"
        prior = db.execute("SELECT phase FROM intent WHERE tenant=? AND project=? AND run=?",key).fetchone()
        if prior not in (("held",),("reviewed",)):
            raise PermissionError("another order")
        return "duplicate"


def resolve(desk,run):
    with desk.control as db:
        db.execute("BEGIN IMMEDIATE")
        record = db.execute("""SELECT actor,reviewer FROM incidents WHERE tenant=? AND project=?
                               AND event='alert'""",SCOPE).fetchone()
        if desk.snapshot(SCOPE)!=("v2",1,"manual",4,0) or not record or (
                record[0]!="ops-duty" or not record[1] or record[0]==record[1] or
                not db.execute("SELECT 1 FROM project_reviewers WHERE tenant=? AND project=? AND reviewer=?",
                               (*SCOPE,record[1])).fetchone()):
            raise PermissionError("unreviewed request")
        if not db.execute("""UPDATE operator.intent SET phase='reviewed'
                    WHERE tenant=? AND project=? AND run=? AND phase='held'""",(*SCOPE,run)).rowcount:
            raise PermissionError("no matching hold")


def project(desk,run):
    with desk.control as db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT phase FROM operator.intent WHERE tenant=? AND project=? AND run=?",
                      (*SCOPE,run)).fetchone()!=("held",):
            raise PermissionError("no durable request")
        before = desk.snapshot(SCOPE)
        if before not in (("v1",1,"auto",1,0),("v1",1,"auto",2,1)):
            raise PermissionError("project changed during recovery")
        # Reuse the incident receipt table, without starting a nested transaction.
        if before[-1]:
            if db.execute("SELECT event,actor,reviewer FROM incidents WHERE tenant=? AND project=?",
                          SCOPE).fetchall()!=[("alert","ops-duty",None)]:
                raise PermissionError("another pause")
            return "duplicate"
        db.execute("INSERT INTO incidents VALUES(?,?,?, ?,NULL)",(*SCOPE,"alert","ops-duty"))
        db.execute("UPDATE projects SET epoch=epoch+1 WHERE tenant=? AND project=?",SCOPE)
        return "applied"


if __name__=="__main__":
    action,folder,run = sys.argv[1:]
    start = now()
    probe = {}
    if action=="accept":
        if os.environ.get("STOP_PATH"):
            # Observe actual contention instead of assuming a scheduled overlap.
            with closing(sqlite3.connect(Path(folder)/"operator.db",timeout=0)) as busy:
                try:
                    # A reader may allow a reservation but block the exclusive commit.
                    busy.execute("BEGIN EXCLUSIVE")
                except sqlite3.OperationalError as exc:
                    if exc.sqlite_errorcode!=sqlite3.SQLITE_BUSY:
                        raise
                    probe["busy"] = now()
                else:
                    raise RuntimeError("missing prior transaction")
        status = request(folder,run)
    elif action=="project":
        with closing(Desk(folder)) as desk:
            status = project(desk,run)
    else:
        raise ValueError(action)
    print(json.dumps(dict(action=action,status=status,pid=os.getpid(),start=start,durable=now(),**probe)),flush=True)
    # After the hold, then again after projection, terminate before the next action.
    os._exit(42)
