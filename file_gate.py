"""Single-host lab. Only the committed catalog makes a private file visible."""
from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path
from uuid import uuid4

from assistant_drill import Desk
from lease_ledger import Ledger, SCOPE
from storage_grants import Pool


@dataclass(frozen=True)
class Grant:
    owner: str
    lease: str
    hold: str
    epoch: int
    version: int


def sync_dir(directory):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class Catalog:
    """Fresh one-order lab, one SQLite writer domain and a private file tree."""
    def __init__(self, root):
        self.root = Path(root)
        self.desk = Desk(root)
        self.ledger = Ledger(self.desk)
        self.db = self.desk.control
        self.pool = Pool(self.db)
        self.files = self.root/"objects"

    def close(self):
        self.desk.close()

    def init(self):
        self.files.mkdir(mode=0o700)
        sync_dir(self.root)
        self.desk.configure(SCOPE,"v1")
        self.pool.init()
        self.pool.register(SCOPE[1],SCOPE[0],1)
        self.db.executescript("""
          CREATE TABLE attempts(
            name TEXT PRIMARY KEY, lease TEXT UNIQUE, hold TEXT UNIQUE, step INTEGER,
            digest TEXT, size INTEGER, status TEXT CHECK(status IN ('pending','synced','live','aborted')));
          CREATE UNIQUE INDEX one_version ON attempts(step) WHERE status='live';
          CREATE TRIGGER no_blob BEFORE INSERT ON progress
            BEGIN SELECT RAISE(ABORT,'catalog only'); END;
          CREATE TRIGGER no_early_drain BEFORE UPDATE OF drained ON holds
            WHEN EXISTS(SELECT 1 FROM attempts WHERE hold=OLD.token AND status IN ('pending','synced'))
            BEGIN SELECT RAISE(ABORT,'unfinished file'); END;
        """)

    def check(self, grant):
        self.ledger._check(grant.lease, grant.owner)
        self.pool.check_hold(*SCOPE,grant.epoch,grant.version,grant.hold,self.pool.clock())

    def latest(self):
        return self.db.execute("""SELECT step,name,digest,size FROM attempts
            WHERE status='live' ORDER BY step DESC LIMIT 1""").fetchone()

    def _verify(self, name, digest, size):
        data = (self.files/name).read_bytes()
        if len(data) != size or sha256(data).hexdigest() != digest:
            raise ValueError("checkpoint damaged")
        return data

    def read(self, grant):
        with self.pool.transaction():
            self.check(grant)
            row = self.latest()
            if not row:
                return 0,None
            data = self._verify(*row[1:])
            self.check(grant)
            return row[0],data

    def stage(self, grant, step, data):
        if type(step) != int or type(data) != bytes or not 0 < len(data) <= 8*1024**2:
            raise ValueError("bad lab checkpoint")
        name = uuid4().hex
        with self.pool.transaction():
            self.check(grant)
            last = self.latest()
            if step != (last[0]+1 if last else 1):
                raise ValueError("unexpected step")
            self.db.execute("INSERT INTO attempts VALUES(?,?,?,?,?,?,'pending')",
                            (name,grant.lease,grant.hold,step,sha256(data).hexdigest(),len(data)))
        return name

    def _lookup(self, grant, name):
        self.check(grant)
        row = self.db.execute("""SELECT step,digest,size,status FROM attempts
                WHERE name=? AND lease=? AND hold=?""",(name,grant.lease,grant.hold)).fetchone()
        if not row or row[-1]=="aborted":
            raise PermissionError("wrong attempt")
        return row

    def materialize(self, grant, name, data, milestone):
        with self.pool.transaction():
            _,digest,size,state = self._lookup(grant,name)
            if state != "pending" or size != len(data) or digest != sha256(data).hexdigest():
                raise ValueError("unexpected content")
            f = (self.files/name).open("xb")
        with f:
            f.write(data)
            f.flush()
            milestone("written")
            with self.pool.transaction():
                self._lookup(grant,name)
            os.fsync(f.fileno())
        sync_dir(self.files)
        with self.pool.transaction():
            self._lookup(grant,name)
            self.db.execute("UPDATE attempts SET status='synced' WHERE name=?",(name,))
        milestone("synced")

    def publish(self, grant, name):
        with self.pool.transaction():
            step,digest,size,status = self._lookup(grant,name)
            if status not in ("synced","live"):
                raise PermissionError("not synced")
            self._verify(name,digest,size)
            if status=="live":
                return "duplicate"
            last = self.latest()
            if step != (last[0]+1 if last else 1):
                raise ValueError("stale step")
            self.check(grant)
            self.db.execute("INSERT INTO retained VALUES(?,?,?)",(name,grant.hold,size))
            self.db.execute("UPDATE attempts SET status='live' WHERE name=?",(name,))
            return "published"

    def reconcile(self, name):
        """Authority only, after the publisher process has definitely exited."""
        with self.pool.transaction():
            row = self.db.execute("SELECT status,digest,size FROM attempts WHERE name=?",(name,)).fetchone()
            if row is None:
                raise KeyError(name)
            if row[0]=="live":
                self._verify(name,*row[1:])
                return "kept"
            (self.files/name).unlink(missing_ok=True)
            sync_dir(self.files)
            self.db.execute("UPDATE attempts SET status='aborted' WHERE name=?",(name,))
            return "removed"
