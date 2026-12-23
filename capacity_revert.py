"""Exercise independent review withdrawals on a disposable controller, then run its fallback."""
from contextlib import closing
from pathlib import Path
import json
import sqlite3
import sys
import time

from alarm_review import require,same
from capacity_archive import replay
from capacity_plan import sha
from capacity_review import audit
from capacity_search import DEVELOPMENT

HELD = ("51421321853","d788b0d2f5ac60b146aa80765ff66ede0ddfdc19",
        "ac728fe36315320aaf59a3cb8a18a2653244f40e98ce31c76f64aebb1e2ac2f6")


def decisions():
    data = replay(*HELD)
    review = data["review"]["review"]
    require(review["release"] is False,"unexpected release")
    rules = {}
    for scope in ("local","methods","objectives"):
        for name,item in sorted(review[scope].items()):
            require(item["decision"]=="reject" and item["control"]==item["rollback"],"unreviewed transition")
            rules[scope+"/"+name] = [item["proposed"],item["control"]]
    require(len(rules)==8,"unexpected decision count")
    return dict(source=list(HELD),rules=rules,verdict=sha(review))


def setup(path,key,gate,decision):
    with closing(sqlite3.connect(path)) as db,db:
        db.executescript("""
            CREATE TABLE active (scope TEXT PRIMARY KEY, proof TEXT, arm TEXT, epoch INTEGER);
            CREATE TABLE history (epoch INTEGER PRIMARY KEY, gate TEXT, before TEXT, after TEXT);
        """)
        db.execute("INSERT INTO active VALUES(?,?,?,0)",(key,sha(decision),decision["rules"][gate][0]))


def switch(path,key,decision,gate,epoch):
    before,after = decision["rules"][gate]
    with closing(sqlite3.connect(path)) as db,db:
        db.execute("BEGIN IMMEDIATE")
        if not db.execute("""UPDATE active SET arm=?,epoch=epoch+1
                    WHERE scope=? AND proof=? AND arm=? AND epoch=?""",
                    (after,key,sha(decision),before,epoch)).rowcount:
            raise PermissionError("stale proposal or mismatched decision")
        db.execute("INSERT INTO history VALUES(?,?,?,?)",(epoch+1,gate,before,after))


def route(path,key,decision):
    with closing(sqlite3.connect(path)) as db:
        db.execute("BEGIN")
        found = db.execute("SELECT arm,epoch FROM active WHERE scope=? AND proof=?",
                           (key,sha(decision))).fetchone()
        history = db.execute("SELECT * FROM history ORDER BY epoch").fetchall()
    if not found or not history or found!=("demand",len(history)):
        raise PermissionError("withdrawn proposal cannot serve")
    previous = history[0][2]
    for i,(epoch,gate,old,new) in enumerate(history,1):
        require(i==epoch and old==previous and decision["rules"][gate]==[old,new],"broken rollback")
        previous = new
    require(previous==found[0],"not restored")
    return found[0],history


def activate(folder,key,index,decision):
    path = Path(folder)/"stage.db"
    gate = list(decision["rules"])[index]
    setup(path,key,gate,decision)
    epoch = 0
    # An intermediate control may itself have been rejected. Never dispatch to it.
    while True:
        try:
            route(path,key,decision)
        except PermissionError:
            pass
        else:
            raise RuntimeError("unreviewed routing")
        switch(path,key,decision,gate,epoch)
        try:
            switch(path,key,decision,gate,epoch)
        except PermissionError:
            pass
        else:
            raise RuntimeError("accepted stale revision")
        epoch += 1
        next_arm = decision["rules"][gate][1]
        if next_arm=="demand":
            break
        gate = "local/"+next_arm
    arm,history = route(path,key,decision)
    return arm,dict(key=key,history=history,denied_before=epoch,duplicate_denied=epoch,
                    activated=time.monotonic_ns(),selected=arm)


def verify(raw,commit,trial):
    decision = decisions()
    require(raw["proposals"]==sha(decision),"review mismatch")
    result = audit(raw,"return",commit,trial,arms=["demand"])
    steps = 0
    last = 0
    require(len(raw["withdrawals"])==len(result)==len(decision["rules"]),"missing decision")
    for i,(gate,entry) in enumerate(zip(decision["rules"],raw["withdrawals"])):
        row = raw["cases"][i]["series"][0]
        route_log = entry["history"]
        old,new = decision["rules"][gate]
        expected = [[1,gate,old,new]]
        if new!="demand":
            expected.append([2,"local/"+new,new,"demand"])
        require(same(route_log,expected) and entry["denied_before"]==entry["duplicate_denied"]==len(expected)
                and entry["key"]==row["key"] and entry["selected"]==row["arm"]=="demand"
                and last<entry["activated"]<row["start"],"incorrect withdrawal")
        last = row["done"]
        steps += len(expected)
    return dict(decisions=len(result),withdrawals=steps,release=False,
                **{k:sum(r["demand"][k] for _,r in result) for k in (
                    "batches","miss","urgent_miss","priority","updates","billed","recoveries","late")})


if __name__=="__main__":
    report = verify(json.loads(Path("return.json").read_bytes()),*sys.argv[1:])
    print(json.dumps(report,sort_keys=True))
