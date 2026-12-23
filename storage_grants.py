"""One lab storage pool. The inventory and order registry are authority inputs.
Tenant, clock and drain receipts are simulated trusted inputs, not network APIs.
"""
from contextlib import contextmanager
from sqlite3 import Connection, connect
from time import monotonic_ns
from uuid import uuid4

from domain_ops import DEMAND

KINDS = ("controller", "volume", "mount", "metadata")
TTL = 10_000_000_000


def capacity(items):
    """Gross headroom excluding reserves, before any of this desk's holds."""
    limits = []
    if items is None:
        return (0,)*4
    for kind in KINDS:
        r = items.get(kind)
        unit, _ = DEMAND[kind]
        if (r is None or r.kind != kind or r.name != kind or r.unit != unit
                or r.healthy is not True or r.tenant != "shared"
                or any(type(x) != int or x < 0 for x in (r.age_s, r.free, r.reserve))
                or r.age_s > 15):
            return (0,)*4
        limits.append(max(0, r.free-r.reserve))
    return tuple(limits)


class Pool:
    """Separate connections share one durable, single-host, single-boot desk."""

    def __init__(self, path, clock=monotonic_ns):
        self.db = path if isinstance(path, Connection) else connect(path, timeout=5)
        self.clock = clock

    def init(self):
        self.db.executescript("""
            CREATE TABLE snapshot(version INTEGER PRIMARY KEY, expires INTEGER,
                iops INTEGER, mib INTEGER, inodes INTEGER, meta INTEGER);
            CREATE TABLE orders(id TEXT PRIMARY KEY, tenant TEXT, epoch INTEGER, enabled INTEGER,
                streams INTEGER, copies INTEGER);
            CREATE TABLE holds(token TEXT PRIMARY KEY, id TEXT, epoch INTEGER, version INTEGER,
                expires INTEGER, iops INTEGER, mib INTEGER, inodes INTEGER, meta INTEGER,
                drained INTEGER DEFAULT 0, UNIQUE(id,epoch));
            CREATE TABLE retained(name TEXT PRIMARY KEY, hold TEXT UNIQUE NOT NULL, bytes INTEGER NOT NULL CHECK(bytes>0));
            CREATE TABLE commits(token TEXT, seq INTEGER, payload BLOB, PRIMARY KEY(token,seq));
        """)

    @contextmanager
    def transaction(self):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            yield self.clock()

    def publish(self, version, items):
        # A newer observation fences old grants even if all values match.
        limits = capacity(items)
        ttl = TTL
        if all(limits):
            ttl = min(ttl, (15-max(items[k].age_s for k in KINDS))*1_000_000_000)
        with self.transaction() as now:
            if type(version) != int or version <= self.db.execute(
                    "SELECT coalesce(max(version),-1) FROM snapshot").fetchone()[0]:
                raise ValueError("out of order")
            self.db.execute("INSERT INTO snapshot VALUES(?,?,?,?,?,?)",
                            (version, now+ttl, *limits))

    def register(self, order, tenant, streams, copies=1):
        if (not order or not tenant or type(streams) != int or streams not in (1,2,3)
                or type(copies) != int or copies not in (1,2)):
            raise ValueError("invalid grant")
        with self.transaction():
            self.db.execute("INSERT INTO orders VALUES(?,?,1,1,?,?)",
                            (order, tenant, streams, copies))

    def change(self, order, epoch, enabled):
        if type(enabled) != bool or type(epoch) != int:
            raise ValueError("control")
        with self.transaction():
            if not self.db.execute("""UPDATE orders SET epoch=epoch+1,enabled=?
                    WHERE id=? AND epoch=? AND enabled<>?""",
                    (enabled, order, epoch, enabled)).rowcount:
                raise PermissionError("stale control")

    def _check(self, tenant, order, epoch, version, now):
        row = self.db.execute("""SELECT streams,copies FROM orders
                WHERE id=? AND tenant=? AND epoch=? AND enabled=1""",
                (order, tenant, epoch)).fetchone()
        snap = self.db.execute("SELECT * FROM snapshot ORDER BY version DESC LIMIT 1").fetchone()
        if (not row or not snap or type(epoch) != int or type(version) != int
                or snap[0] != version or now >= snap[1]):
            raise PermissionError("unapproved order or observation")
        return row, snap

    def used(self):
        iops, mib, inodes, meta = (v or 0 for v in self.db.execute("""SELECT sum(iops),sum(mib),
                sum(inodes),sum(meta) FROM holds WHERE drained=0""").fetchone())
        saved, files = self.db.execute("""SELECT coalesce(sum(bytes),0), count(*) FROM retained
                WHERE NOT EXISTS(SELECT 1 FROM holds WHERE token=retained.hold AND drained=0)""").fetchone()
        return iops, mib + (saved+1048575)//1048576, inodes+files, meta

    def check_hold(self, tenant, order, epoch, version, token, now):
        """Call inside the same write transaction as the guarded effect."""
        if not self.db.in_transaction:
            raise RuntimeError("transaction required")
        self._check(tenant, order, epoch, version, now)
        if not self.db.execute("""SELECT 1 FROM holds WHERE token=? AND id=? AND epoch=?
                AND version=? AND expires>? AND drained=0""",
                (token, order, epoch, version, now)).fetchone():
            raise PermissionError("fenced")

    def reserve(self, tenant, order, epoch, version):
        with self.transaction() as now:
            return self.reserve_locked(tenant,order,epoch,version,now)

    def reserve_locked(self, tenant, order, epoch, version, now):
        if not self.db.in_transaction:
            raise RuntimeError("quota transaction required")
        (streams, copies), snap = self._check(tenant, order, epoch, version, now)
        old = self.db.execute("""SELECT token,epoch,version,expires,drained FROM holds
                WHERE id=? AND (epoch=? OR drained=0)""", (order, epoch)).fetchone()
        if old:
            if old[1:3] == (epoch,version) and old[3] > now and not old[4]:
                return old[0]
            raise PermissionError("drain and renew order first")
        need = tuple(DEMAND[k][1]*streams*copies for k in KINDS)
        if any(u+n > cap for u,n,cap in zip(self.used(),need,snap[2:])):
            raise BufferError("shared capacity")
        token = uuid4().hex
        self.db.execute("INSERT INTO holds VALUES(?,?,?,?,?,?,?,?,?,0)",
                        (token, order, epoch, version, snap[1], *need))
        return token

    def commit(self, tenant, order, epoch, version, token, seq, payload):
        # Only a tiny lab payload. No filesystem or external writer side effects.
        if type(seq) != int or seq < 1 or type(payload) != bytes or not 0 < len(payload) <= 4096:
            raise ValueError("lab payload")
        with self.transaction() as now:
            self.check_hold(tenant, order, epoch, version, token, now)
            previous = self.db.execute("""SELECT seq,payload FROM commits WHERE token=?
                    ORDER BY seq DESC LIMIT 1""", (token,)).fetchone()
            if previous == (seq,payload):
                return False
            if seq != (previous[0]+1 if previous else 1):
                raise ValueError("conflicting or skipped write")
            self.db.execute("INSERT INTO commits VALUES(?,?,?)", (token, seq, payload))
            return True

    def confirm_drain(self, order, token):
        # Authority-only. A revoked or expired writer might still be draining.
        with self.transaction():
            if not self.db.execute("""UPDATE holds SET drained=1
                    WHERE id=? AND token=? AND drained=0""", (order,token)).rowcount:
                raise PermissionError("wrong drain receipt")
