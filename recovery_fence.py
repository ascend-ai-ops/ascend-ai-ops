"""Single replacement site. The authority lives outside both read-only checkpoint volumes."""
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from time import monotonic_ns
from uuid import uuid4


def packed(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False)


def fingerprint(value):
    return sha256(packed(value).encode()).hexdigest()


def initialize(path,anchor,proof):
    Path(path).touch(exist_ok=False)
    with closing(sqlite3.connect(path)) as db,db:
        db.execute("CREATE TABLE state(anchor TEXT,proof TEXT,version INT,permit TEXT,owner TEXT,final TEXT)")
        db.execute("INSERT INTO state VALUES(?,?,0,NULL,NULL,NULL)",(anchor,proof))
        db.execute("CREATE TABLE trail(body TEXT)")


def connect(path):
    return sqlite3.connect(Path(path).resolve().as_uri()+"?mode=rw",uri=True,timeout=10)


def history(path):
    with closing(connect(path)) as db:
        return [json.loads(row[0]) for row in db.execute("SELECT body FROM trail ORDER BY rowid")]


def govern(path,version,volume=None):
    """Trusted lab operator advances an expected revision. No worker has this interface."""
    with closing(connect(path)) as db,db:
        db.execute("BEGIN IMMEDIATE")
        anchor,current,active,done = db.execute("SELECT anchor,version,permit,final FROM state").fetchone()
        if done or type(version)!=int or version!=current or bool(volume)==bool(active):
            raise ValueError("stale or invalid change")
        now = monotonic_ns()
        if volume:
            ticket = dict(version=current+1,anchor=anchor,volume=volume,challenge=uuid4().hex,
                          expires=now+120_000_000_000)
        else:
            ticket = None
        db.execute("UPDATE state SET version=version+1,permit=?,owner=NULL",
                   (packed(ticket) if ticket else None,))
        db.execute("INSERT INTO trail VALUES(?)",(packed(dict(op="grant" if ticket else "revoke",
                   at=now,version=current+1,ticket=ticket)),))
        return ticket


def act(path,ticket,instance,mounted,result=None):
    """Trusted host supplies Docker inspection by immutable container ID. Never hold a lock across CPU work."""
    with closing(connect(path)) as db,db:
        db.execute("BEGIN IMMEDIATE")
        expected,version,active,owner,done = db.execute(
            "SELECT proof,version,permit,owner,final FROM state").fetchone()
        now = monotonic_ns()
        if done:
            status = "closed"
        elif active is None:
            status = "revoked"
        elif active!=packed(ticket):
            status = "obsolete"
        elif now>=ticket["expires"]:
            status = "expired"
        elif mounted!=ticket["volume"]:
            status = "wrong-volume"
        elif not instance:
            status = "unknown-worker"
        elif result is None:
            if owner:
                status = "occupied"
            else:
                db.execute("UPDATE state SET owner=?",(instance,))
                status = "claimed"
        elif instance!=owner:
            status = "wrong-worker"
        elif (result.get("challenge")!=ticket["challenge"] or result.get("anchor")!=ticket["anchor"]
              or fingerprint(result.get("proofs"))!=expected):
            status = "wrong-result"
        else:
            db.execute("UPDATE state SET final=?",(packed(result),))
            status = "verified"
        entry = dict(op="claim" if result is None else "submit",at=now,version=version,
                     ticket=ticket,instance=instance,mounted=mounted,status=status,
                     result=fingerprint(result) if result is not None else None)
        db.execute("INSERT INTO trail VALUES(?)",(packed(entry),))
        return status
