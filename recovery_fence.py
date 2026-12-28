"""Single replacement site. The authority lives outside both read-only checkpoint volumes."""
from contextlib import closing, contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from time import monotonic_ns
from uuid import uuid4

from durable_budget import boot


def packed(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False)


def fingerprint(value):
    return sha256(packed(value).encode()).hexdigest()


def witness(path):
    path = Path(path)
    return path.parent/"witness"/path.name


def digest_state(db):
    # The exercise is bounded to one batch. Cover both decisions and their cumulative effects.
    return fingerprint([db.execute("SELECT * FROM main."+name+" ORDER BY rowid").fetchall()
                        for name in ("state","clock","trail")])


@contextmanager
def transaction(path,create=False):
    def uri(target):
        return Path(target).resolve().as_uri()+"?mode=rw"

    with closing(sqlite3.connect(uri(path),uri=True,timeout=10)) as db,db:
        db.execute("ATTACH DATABASE ? AS receipt",(uri(witness(path)),))
        for name in ("main","receipt"):
            if db.execute("PRAGMA "+name+".journal_mode").fetchone()!=("delete",):
                raise ValueError("requires rollback journals")
            db.execute("PRAGMA "+name+".synchronous=FULL")
        db.execute("BEGIN IMMEDIATE")
        if create:
            db.execute("CREATE TABLE receipt.seal(id INTEGER PRIMARY KEY CHECK(id=1),digest TEXT)")
        elif db.execute("SELECT digest FROM receipt.seal WHERE id=1").fetchall()!=[(digest_state(db),)]:
            raise ValueError("stale authority snapshot")
        yield db
        db.execute("INSERT OR REPLACE INTO receipt.seal VALUES(1,?)",(digest_state(db),))


def initialize(path,anchor,proof):
    witness(path).parent.mkdir(exist_ok=True)
    witness(path).touch(exist_ok=False)
    Path(path).touch(exist_ok=False)
    with transaction(path,create=True) as db:
        db.execute("CREATE TABLE state(anchor TEXT,proof TEXT,version INT,permit TEXT,owner TEXT,final TEXT)")
        db.execute("INSERT INTO state VALUES(?,?,0,NULL,NULL,NULL)",(anchor,proof))
        db.execute("CREATE TABLE trail(body TEXT)")
        db.execute("CREATE TABLE clock(host TEXT, last_tick INTEGER)")
        db.execute("INSERT INTO clock VALUES(?,?)",(boot(),monotonic_ns()))


def tick(db):
    # This is the destination's clock. The source host's monotonic clock never travels.
    host,last = db.execute("SELECT host,last_tick FROM clock").fetchone()
    now = monotonic_ns()
    if host!=boot() or now<=last:
        raise ValueError("untrusted site clock")
    db.execute("UPDATE clock SET last_tick=?",(now,))
    return now


def history(path):
    with transaction(path) as db:
        return [json.loads(row[0]) for row in db.execute("SELECT body FROM trail ORDER BY rowid")]


def govern(path,version,volume=None):
    """Trusted lab operator advances an expected revision. No worker has this interface."""
    with transaction(path) as db:
        anchor,current,active,done = db.execute("SELECT anchor,version,permit,final FROM state").fetchone()
        if done or type(version)!=int or version!=current or bool(volume)==bool(active):
            raise ValueError("stale or invalid change")
        now = tick(db)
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


def decide(ticket,instance,mounted,result,*,expected,active,owner,done,now):
    """Evaluate a claim or submission against the authority visible at this instant."""
    if done:
        return "closed"
    if active is None:
        return "revoked"
    if active!=packed(ticket):
        return "obsolete"
    if now>=ticket["expires"]:
        return "expired"
    if mounted!=ticket["volume"]:
        return "wrong-volume"
    if not instance:
        return "unknown-worker"
    if result is None:
        return "occupied" if owner else "claimed"
    if instance!=owner:
        return "wrong-worker"
    if (result.get("challenge")!=ticket["challenge"] or result.get("anchor")!=ticket["anchor"]
          or fingerprint(result.get("proofs"))!=expected):
        return "wrong-result"
    return "verified"


def act(path,ticket,instance,mounted,result=None):
    """Trusted host supplies Docker inspection by immutable container ID. Never hold a lock across CPU work."""
    with transaction(path) as db:
        expected,version,active,owner,done = db.execute(
            "SELECT proof,version,permit,owner,final FROM state").fetchone()
        now = tick(db)
        status = decide(ticket,instance,mounted,result,expected=expected,active=active,
                        owner=owner,done=done,now=now)
        if status=="claimed":
            db.execute("UPDATE state SET owner=?",(instance,))
        elif status=="verified":
            db.execute("UPDATE state SET final=?",(packed(result),))
        entry = dict(op="claim" if result is None else "submit",at=now,version=version,
                     ticket=ticket,instance=instance,mounted=mounted,status=status,
                     result=fingerprint(result) if result is not None else None)
        db.execute("INSERT INTO trail VALUES(?)",(packed(entry),))
        return status
