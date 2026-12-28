"""Bound offline recovery of a closed synthetic order. No promotion or posting on a recovered copy."""
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from alarm_review import same
from fork_journal import Witnessed,attach,backup,head,provision,read
from meter_service import canonical,validate
from meter_volume import Fenced,open_existing


def digest(value):
    return sha256(canonical(value).encode()).hexdigest()


def store(root):
    return Witnessed(*(Path(root)/name for name in ("journal.db","progress.db","sender.db")))


def files(ref):
    return ref.journal,ref.witness,ref.sender


def mark(db,book):
    db.execute("CREATE TABLE archive_only(book TEXT PRIMARY KEY)")
    db.execute("INSERT INTO archive_only VALUES(?)",(book,))


def export_closed(source,root,book):
    # The source has stopped receiving work. Seal the extracted copy before shipping it.
    target = store(root)
    Path(root).mkdir()
    for src,dest in zip(files(source),files(target)):
        backup(src,dest)
    with closing(open_existing(target.journal)) as db,db:
        db.execute("BEGIN IMMEDIATE")
        mark(db,book)
    return target


def trusted(path,pin,rev,key):
    """The pin is a trusted workflow dependency, never obtained from the restored disks."""
    try:
        raw = Path(path).read_bytes()
    except OSError as exc:
        raise Fenced("missing confirmation") from exc
    if not pin or sha256(raw).hexdigest()!=pin:
        raise Fenced("wrong confirmation")
    doc = json.loads(raw)
    run = key+"-A-bounded-warm-sliced"
    if (doc["rev"],doc["run"],doc["status"])!=(rev,run,"closed"):
        raise Fenced("wrong scope")
    rows = doc["history"]
    if (len(rows)!=7 or not same(doc["head"],head(rows)) or
            [r[3] for r in rows]!=["inserted"]*6+["duplicate"] or not same(rows[-1][2],rows[-2][2])):
        raise Fenced("incomplete confirmation")
    for epoch,writer,msg,_ in rows:
        validate(msg)
        if epoch!=1 or writer!=doc["writer"] or msg["run"]!=run:
            raise Fenced("wrong record binding")
    return doc


def verify_copy(db,doc):
    book = doc["book"]
    require_rows = [(book,1,doc["writer"],*doc["head"])]
    if (db.execute("SELECT book FROM main.archive_only").fetchall()!=[(book,)] or
        db.execute("SELECT book FROM main.witness_required").fetchall()!=[(book,)] or
        db.execute("SELECT epoch,writer FROM main.grant_state").fetchall()!=[(1,doc["writer"])] or
        db.execute("SELECT * FROM proof.confirmed").fetchall()!=require_rows or
        db.execute("SELECT * FROM origin.ack").fetchall()!=require_rows or
        not same(read(db,book),doc["history"])):
        raise Fenced("outside closed history")


def original_position(history,query):
    """Match the complete payload. A position alone does not authorize a lookup."""
    return next((i for i,(_,_,msg,status) in enumerate(history,1)
                 if status=="inserted" and same(msg,query)),None)


def lookup(ref,source,pin,rev,key,query):
    """Recheck the authority and all three read-only files on every resolution."""
    doc = trusted(source,pin,rev,key)
    def uri(f):
        return f.resolve().as_uri()+"?mode=ro"
    try:
        with closing(sqlite3.connect(uri(ref.journal),uri=True)) as db,db:
            db.execute("ATTACH DATABASE ? AS proof",(uri(ref.witness),))
            db.execute("ATTACH DATABASE ? AS origin",(uri(ref.sender),))
            db.execute("PRAGMA query_only=ON")
            db.execute("BEGIN")
            verify_copy(db,doc)
            index = original_position(doc["history"],query)
            if index is None:
                raise Fenced("unknown or conflicting receipt")
            return dict(result="already_recorded",position=index,event=doc["history"][index-1][2]["event"],
                        head=doc["head"],additional_units=0)
    except sqlite3.Error as exc:
        raise Fenced("unavailable recovery copy") from exc


def rebuild(root,source,pin,rev,key):
    """Materialize a new read-only copy. Never re-dispatch a charge or edit the rolled-back store."""
    doc = trusted(source,pin,rev,key)
    book,writer = doc["book"],doc["writer"]
    root = Path(root)
    if root.exists():
        raise FileExistsError(root)
    with TemporaryDirectory(dir=root.parent) as stage:
        work = Path(stage)/"copy"
        work.mkdir()
        ref = provision(*files(store(work)),book)
        with closing(open_existing(ref.journal)) as db,db:
            attach(db,ref)
            db.execute("BEGIN IMMEDIATE")
            mark(db,book)
            db.execute("UPDATE grant_state SET epoch=1,writer=?",(writer,))
            db.executemany("INSERT INTO records VALUES(?,?)",
                           [(n,canonical(row)) for n,row in enumerate(doc["history"],1)])
            for table in ("proof.confirmed","origin.ack"):
                db.execute("UPDATE "+table+" SET epoch=1,writer=?,n=?,digest=? WHERE book=?",
                           (writer,*doc["head"],book))
            verify_copy(db,doc)
        work.rename(root)
    return store(root)
