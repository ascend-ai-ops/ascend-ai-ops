"""Single-host SQLite volume identity and transactional fencing for the CPU lab."""
from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3


class Fenced(PermissionError):
    pass


def open_existing(path):
    return sqlite3.connect(Path(path).resolve().as_uri()+"?mode=rw",uri=True)


def _prefix(db,limit=None):
    count, = db.execute("SELECT count(*) FROM deliveries").fetchone()
    if limit is not None:
        if type(limit)!=int or limit<0 or limit>count:
            raise Fenced("missing receipt history")
        count = limit
    rows = db.execute("""SELECT d.run,d.event,d.disposition,r.body FROM deliveries d
                         LEFT JOIN received r ON r.run=d.run AND r.event=d.event
                         ORDER BY d.rowid LIMIT ?""",(count,)).fetchall()
    if any(row[-1] is None for row in rows):
        raise Fenced("missing original charge or credit")
    return [count,sha256(json.dumps(rows,separators=(",",":")).encode()).hexdigest()]


def provision(path,volume):
    """Explicit first boot only. A missing mount must never cause a new book on takeover."""
    if not re.fullmatch("[0-9a-f]{32}",volume):
        raise ValueError("bad volume identifier")
    from meter_service import init
    Path(path).touch(mode=0o600,exist_ok=False)
    init(path)
    with closing(open_existing(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE authority(id INTEGER PRIMARY KEY CHECK(id=1),volume TEXT,epoch INTEGER)")
        db.execute("INSERT INTO authority VALUES(1,?,0)",(volume,))


@dataclass(frozen=True)
class Binding:
    path: str
    volume: str
    epoch: int

    def guard(self,db):
        if not db.in_transaction or db.execute(
                "SELECT volume,epoch FROM authority WHERE id=1").fetchone()!=(self.volume,self.epoch):
            raise Fenced("inactive writer")

    def ready(self):
        with closing(open_existing(self.path)) as db, db:
            db.execute("BEGIN")
            self.guard(db)
            return dict(ready=True,volume=self.volume,epoch=self.epoch,head=_prefix(db))


def claim(path,volume,previous,anchor):
    if type(previous)!=int or previous<0 or (previous>0 and not anchor):
        raise Fenced("missing authority or external receipt anchor")
    grant = Binding(str(path),volume,previous+1)
    with closing(open_existing(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("PRAGMA quick_check").fetchall()!=[("ok",)]:
            raise Fenced("database integrity")
        if anchor is not None and _prefix(db,anchor[0])!=anchor:
            raise Fenced("receipt history changed")
        if not db.execute("""UPDATE authority SET epoch=epoch+1
               WHERE id=1 AND volume=? AND epoch=?""",(volume,previous)).rowcount:
            raise Fenced("wrong volume or obsolete handover")
    return grant


def connect(store):
    return open_existing(store.path if isinstance(store,Binding) else store)


def authorize(store,db):
    if isinstance(store,Binding):
        store.guard(db)
    elif db.execute("SELECT 1 FROM sqlite_master WHERE name='authority'").fetchone():
        raise Fenced("managed volume requires binding")
