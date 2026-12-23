"""Single trusted journal and disposable receipt copies. Small, bounded CPU drill."""
from contextlib import closing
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


def promote(path,book,writer,previous,current,candidate):
    """Supervisor only. Compare both the last observation and the restored prefix."""
    valid_id(writer)
    if type(previous)!=int or previous<0:
        raise Fenced("generation")
    with closing(open_existing(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        rows = read(db,book)
        prefix(rows,candidate)
        prefix(rows,current)
        if current!=head(rows) or not db.execute(
                "UPDATE grant_state SET epoch=epoch+1,writer=? WHERE epoch=? AND writer<>?",
                (writer,previous,writer)).rowcount:
            raise Fenced("stale promotion")
    return previous+1


def classify(rows,message):
    for _,_,old,_ in rows:
        if (old["run"],old["event"])==(message["run"],message["event"]):
            return "duplicate" if canonical(old)==canonical(message) else "conflict"
    return "inserted"


def commit(path,book,writer,epoch,anchor,message=None):
    valid_id(writer)
    if message is not None:
        validate(message)
    with closing(open_existing(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        if type(epoch)!=int or epoch<1 or db.execute(
                "SELECT epoch,writer FROM grant_state").fetchall()!=[(epoch,writer)]:
            raise Fenced("inactive writer")
        rows = read(db,book)
        prefix(rows,anchor)
        if message is not None:
            item = [epoch,writer,message,classify(rows,message)]
            rows.append(item)
            db.execute("INSERT INTO records VALUES(?,?)",(len(rows),canonical(item)))
        return dict(tail=rows[anchor[0]:],head=head(rows))


def sync(path,book,writer,epoch,exchange,message=None,after=None):
    """The cache is never sufficient for a read or a write, even after preflight."""
    with closing(open_existing(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        rows = read(db,book)
        response = exchange(book=book,writer=writer,epoch=epoch,anchor=head(rows),message=message)
        if after:
            after(response)
        for item in response["tail"]:
            rows.append(item)
            db.execute("INSERT INTO records VALUES(?,?)",(len(rows),canonical(item)))
        if head(rows)!=response["head"]:
            raise Fenced("incomplete replay")
        if message is not None and (not response["tail"] or rows[-1][:3]!=[epoch,writer,message]):
            raise Fenced("unbound reply")
    return rows


def inspect(path,book):
    with closing(open_existing(path)) as db, db:
        db.execute("BEGIN")
        return read(db,book)


def snapshot(rows,run):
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
