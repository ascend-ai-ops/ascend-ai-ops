"""Single trusted journal and disposable receipt copies. Small, bounded CPU drill."""
from contextlib import closing, contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3

from meter_service import canonical, validate
from meter_volume import Fenced, open_existing


def valid_id(value):
    if type(value)!=str or not re.fullmatch("[0-9a-f]{32}",value):
        raise Fenced("missing external identity")


def create(path,book,primary=False):
    valid_id(book)
    Path(path).touch(mode=0o600,exist_ok=False)
    with closing(open_existing(path)) as db, db:
        db.execute("CREATE TABLE records(seq INTEGER PRIMARY KEY, line TEXT NOT NULL)")
        db.execute("CREATE TABLE identity(book TEXT NOT NULL)")
        db.execute("INSERT INTO identity VALUES(?)",(book,))
        if primary:
            db.execute("CREATE TABLE grant_state(epoch INTEGER, writer TEXT)")
            db.execute("INSERT INTO grant_state VALUES(0,'')")


def read(db,book):
    valid_id(book)
    if db.execute("SELECT book FROM identity").fetchall()!=[(book,)]:
        raise Fenced("wrong book")
    rows = []
    for seq,line in db.execute("SELECT seq,line FROM records ORDER BY seq"):
        if seq!=len(rows)+1:
            raise Fenced("gap")
        rows.append(json.loads(line))
    return rows


def head(rows):
    return [len(rows),sha256(canonical(rows).encode()).hexdigest()]


def prefix(rows,anchor):
    if (type(anchor)!=list or len(anchor)!=2 or type(anchor[0])!=int or
            not 0<=anchor[0]<=len(rows) or head(rows[:anchor[0]])!=anchor):
        raise Fenced("divergent history")


@dataclass(frozen=True)
class Witnessed:
    journal: Path
    witness: Path
    sender: Path


def provision(journal,witness,sender,book):
    """New lab book only. The operator supplies a separately mounted witness file."""
    store = Witnessed(Path(journal),Path(witness),Path(sender))
    valid_id(book)
    store.sender.touch(mode=0o600,exist_ok=False)
    store.witness.touch(mode=0o600,exist_ok=False)
    store.journal.touch(mode=0o600,exist_ok=False)
    with closing(open_existing(store.journal)) as db,db:
        attach(db,store)
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE records(seq INTEGER PRIMARY KEY, line TEXT NOT NULL)")
        db.execute("CREATE TABLE identity(book TEXT NOT NULL)")
        db.execute("INSERT INTO identity VALUES(?)",(book,))
        db.execute("CREATE TABLE grant_state(epoch INTEGER,writer TEXT)")
        db.execute("INSERT INTO grant_state VALUES(0,'')")
        db.execute("CREATE TABLE witness_required(book TEXT NOT NULL)")
        db.execute("INSERT INTO witness_required VALUES(?)",(book,))
        db.execute("CREATE TABLE proof.confirmed(book TEXT PRIMARY KEY,epoch,writer,n,digest)")
        db.execute("INSERT INTO proof.confirmed VALUES(?,0,'',?,?)",(book,*head([])))
        db.execute("CREATE TABLE origin.ack(book TEXT PRIMARY KEY,epoch,writer,n,digest)")
        db.execute("INSERT INTO origin.ack VALUES(?,0,'',?,?)",(book,*head([])))
    return store


def attach(db,store):
    if not store.witness.is_file() or store.witness.samefile(store.journal):
        raise Fenced("missing or aliased witness")
    db.execute("ATTACH DATABASE ? AS proof",(store.witness.resolve().as_uri()+"?mode=rw",))
    if (not store.sender.is_file() or store.sender.samefile(store.journal)
            or store.sender.samefile(store.witness)):
        raise Fenced("missing or aliased sender")
    db.execute("ATTACH DATABASE ? AS origin",(store.sender.resolve().as_uri()+"?mode=rw",))
    for schema in ("main","proof","origin"):
        if db.execute("PRAGMA "+schema+".journal_mode").fetchone()!=("delete",):
            raise Fenced("requires local rollback journals")
        db.execute("PRAGMA "+schema+".synchronous=FULL")


def protect_recipient(db):
    if db.execute("SELECT 1 FROM main.sqlite_master WHERE name IN ('recipient_only','projection_only')").fetchone():
        raise Fenced("requires recipient protocol")


def requires_witness(db):
    return bool(db.execute("SELECT 1 FROM main.sqlite_master WHERE name='witness_required'").fetchone())


def evidence(db,book):
    grants = db.execute("SELECT epoch,writer FROM main.grant_state").fetchall()
    if len(grants)!=1:
        raise Fenced("ambiguous writer")
    return (book,*grants[0],*head(read(db,book)))


@contextmanager
def transaction(path,book):
    """Check the three files inside the same transaction, even on lookup and promotion."""
    managed = isinstance(path,Witnessed)
    with closing(open_existing(path.journal if managed else path)) as db,db:
        if managed:
            attach(db,path)
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT 1 FROM main.sqlite_master WHERE name='archive_only'").fetchone():
            raise Fenced("closed copy requires independent receipt")
        protect_recipient(db)
        if requires_witness(db)!=managed:
            raise Fenced("witness binding mismatch")
        if managed:
            if (db.execute("SELECT book FROM main.witness_required").fetchall()!=[(book,)] or
                    db.execute("SELECT * FROM proof.confirmed").fetchall()!=[evidence(db,book)]):
                raise Fenced("receipt history or authority diverged")
            ack = db.execute("SELECT * FROM origin.ack").fetchall()
            _,epoch,writer,_,_ = evidence(db,book)
            if (len(ack)!=1 or ack[0][0]!=book or type(ack[0][1])!=int or not 0<=ack[0][1]<=epoch
                    or (ack[0][1]==epoch and ack[0][2]!=writer)):
                raise Fenced("sender remembers a different writer")
            prefix(read(db,book),list(ack[0][3:]))
        yield db
        if managed:
            _,epoch,writer,count,digest = evidence(db,book)
            if db.execute("UPDATE proof.confirmed SET epoch=?,writer=?,n=?,digest=? WHERE book=?",
                          (epoch,writer,count,digest,book)).rowcount!=1:
                raise Fenced("witness update failed")


def acknowledge(store,book,writer,epoch,receipt):
    """The sender advances its lower bound only after matching a returned receipt."""
    if not isinstance(store,Witnessed):
        raise Fenced("unbound sender")
    with transaction(store,book) as db:
        if not receipt or type(epoch)!=int or epoch<1:
            raise Fenced("missing confirmation")
        valid_id(writer)
        prefix(read(db,book),receipt)
        if db.execute("SELECT epoch,writer FROM grant_state").fetchall()!=[(epoch,writer)]:
            raise Fenced("superseded acknowledgement")
        if db.execute("UPDATE origin.ack SET epoch=?,writer=?,n=?,digest=? WHERE book=? AND n<=?",
                      (epoch,writer,*receipt,book,receipt[0])).rowcount!=1:
            raise Fenced("cannot forget acknowledged work")


def promote(path,book,writer,previous,current,candidate):
    """Supervisor only. Compare both the last observation and the restored prefix."""
    valid_id(writer)
    if type(previous)!=int or previous<0:
        raise Fenced("generation")
    with transaction(path,book) as db:
        rows = read(db,book)
        prefix(rows,candidate)
        prefix(rows,current)
        replay_deltas(rows)
        if current!=head(rows) or not db.execute(
                "UPDATE grant_state SET epoch=epoch+1,writer=? WHERE epoch=? AND writer<>?",
                (writer,previous,writer)).rowcount:
            raise Fenced("stale promotion")
    return previous+1


def _disposition(original,message):
    if original is None:
        return "inserted"
    return "duplicate" if canonical(original)==canonical(message) else "conflict"


def classify(rows,message):
    for _,_,old,_ in rows:
        if (old["run"],old["event"])==(message["run"],message["event"]):
            return _disposition(old,message)
    return _disposition(None,message)


def replay_deltas(rows):
    """Validate full bodies before projecting away retry contents. A dispute has no payable delta."""
    originals = {}
    deltas = []
    for row in rows:
        if not isinstance(row,(list,tuple)) or len(row)!=4:
            raise Fenced("invalid journal record")
        _,_,message,status = row
        try:
            validate(message)
        except ValueError as exc:
            raise Fenced("invalid journal message") from exc
        key = message["run"],message["event"]
        if status!=_disposition(originals.get(key),message):
            raise Fenced("journal disposition disagrees with original")
        if status=="inserted":
            originals[key] = message
            deltas.append(message["units"])
        else:
            deltas.append(0 if status=="duplicate" else None)
    return deltas


def commit(path,book,writer,epoch,anchor,message=None):
    valid_id(writer)
    if message is not None:
        validate(message)
    with transaction(path,book) as db:
        if type(epoch)!=int or epoch<1 or db.execute(
                "SELECT epoch,writer FROM grant_state").fetchall()!=[(epoch,writer)]:
            raise Fenced("inactive writer")
        rows = read(db,book)
        prefix(rows,anchor)
        replay_deltas(rows)
        if message is not None:
            item = [epoch,writer,message,classify(rows,message)]
            rows.append(item)
            db.execute("INSERT INTO records VALUES(?,?)",(len(rows),canonical(item)))
        return dict(tail=rows[anchor[0]:],head=head(rows))


def sync(path,book,writer,epoch,exchange,message=None,after=None):
    """The cache is never sufficient for a read or a write, even after preflight."""
    with closing(open_existing(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        protect_recipient(db)
        if requires_witness(db):
            raise Fenced("cannot use a managed journal as a cache")
        rows = read(db,book)
        response = exchange(book=book,writer=writer,epoch=epoch,anchor=head(rows),message=message)
        if after:
            after(response)
        start = len(rows)+1
        rows.extend(response["tail"])
        if head(rows)!=response["head"]:
            raise Fenced("incomplete replay")
        if message is not None and (not response["tail"] or rows[-1][:3]!=[epoch,writer,message]):
            raise Fenced("unbound reply")
        replay_deltas(rows)
        for number,item in enumerate(response["tail"],start):
            db.execute("INSERT INTO records VALUES(?,?)",(number,canonical(item)))
    return rows


def inspect(path,book):
    if isinstance(path,Witnessed):
        with transaction(path,book) as db:
            return read(db,book)
    with closing(open_existing(path)) as db, db:
        db.execute("BEGIN")
        protect_recipient(db)
        if requires_witness(db):
            raise Fenced("missing witness")
        return read(db,book)


def snapshot(rows,run):
    replay_deltas(rows)
    events,visits = [],[]
    for _,_,msg,result in rows:
        if msg["run"]==run:
            visits.append([msg["event"],result])
            if result=="inserted":
                events.append(msg)
    return dict(events=events,visits=visits)


def backup(path,target):
    with closing(open_existing(path)) as source, closing(sqlite3.connect(target)) as dest:
        source.backup(dest)
