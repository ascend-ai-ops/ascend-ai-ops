"""Project-scoped rollout with durable synthetic tool receipts."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory


def matches_grant(version, issued, current):
    """Compare version, mode and epoch only. Desk.current separately enforces stops."""
    active_version, mode, epoch = current
    return active_version == version and mode == "auto" and issued == epoch


class Desk:
    def __init__(self, directory):
        self.control = sqlite3.connect(Path(directory) / "control.db")
        self.tool = sqlite3.connect(Path(directory) / "repair.db")
        self.control.executescript("""
            CREATE TABLE IF NOT EXISTS projects (
              tenant TEXT, project TEXT, version TEXT, enabled INTEGER, mode TEXT,
              PRIMARY KEY(tenant,project));
            CREATE TABLE IF NOT EXISTS project_reviewers (
              tenant TEXT, project TEXT, reviewer TEXT NOT NULL,
              PRIMARY KEY(tenant,project,reviewer));
            CREATE TABLE IF NOT EXISTS incidents (
              tenant TEXT, project TEXT, event TEXT, actor TEXT NOT NULL, reviewer TEXT,
              PRIMARY KEY(tenant,project,event));
            CREATE TABLE IF NOT EXISTS manuals (
              tenant TEXT, project TEXT, version TEXT, reference TEXT,
              PRIMARY KEY(tenant,project,version));
            CREATE TABLE IF NOT EXISTS intents (
              tenant TEXT, project TEXT, request TEXT, version TEXT, asset TEXT,
              status TEXT, receipt INTEGER, PRIMARY KEY(tenant,project,request));
        """)
        with self.control:
            self.control.execute("BEGIN IMMEDIATE")
            # Older queued intents have no authority after upgrade.
            for table, default in (("projects", 1), ("intents", 0)):
                if "epoch" not in {r[1] for r in self.control.execute(f"PRAGMA table_info({table})")}:
                    self.control.execute(f"ALTER TABLE {table} ADD COLUMN epoch INTEGER NOT NULL DEFAULT {default}")
        with self.tool:
            self.tool.execute("""CREATE TABLE IF NOT EXISTS tickets (
              id INTEGER PRIMARY KEY, tenant TEXT, project TEXT, request TEXT,
              version TEXT, asset TEXT, UNIQUE(tenant,project,request))""")

        if self.has_stop():
            from handover_stop import attach
            try:
                attach(self.control,directory)
            except Exception:
                self.close()
                raise

    def has_stop(self):
        return bool(self.control.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='bound_stop'").fetchone())

    def close(self):
        self.control.close()
        self.tool.close()

    def configure(self, scope, version, *, reviewers=()):
        """The project's review roster is supplied by the operator at setup."""
        if not isinstance(reviewers, (tuple,list)) or any(
                not isinstance(name,str) or not name.strip() or name!=name.strip() for name in reviewers):
            raise ValueError("invalid project reviewers")
        with self.control:
            self.control.execute("INSERT INTO projects VALUES(?,?,?,1,'auto',1)", (*scope, version))
            self.control.executemany("INSERT INTO project_reviewers VALUES(?,?,?)",
                                     ((*scope,name) for name in reviewers))
            for index in ("v1", "v2"):
                self.control.execute("INSERT INTO manuals VALUES(?,?,?,?)",
                                     (*scope, index, "/".join((*scope, index))))

    def change(self, scope, version, enabled=None, mode=None):
        with self.control:
            self.control.execute("""UPDATE projects SET version=?, enabled=coalesce(?,enabled),
                                  mode=coalesce(?,mode), epoch=epoch+1
                                  WHERE tenant=? AND project=?""", (version, enabled, mode, *scope))

    def incident(self, scope, event, actor, resolve=False):
        # Synthetic principals supplied by the drill, not authenticated identities.
        if not event or not actor:
            raise ValueError("missing incident identity")
        with self.control:
            self.control.execute("BEGIN IMMEDIATE")
            self.snapshot(scope)
            if resolve:
                if not self.control.execute("""SELECT 1 FROM project_reviewers
                        WHERE tenant=? AND project=? AND reviewer=?""", (*scope,actor)).fetchone():
                    raise PermissionError("not a reviewer")
                changed = self.control.execute("""UPDATE incidents SET reviewer=?
                    WHERE tenant=? AND project=? AND event=? AND actor<>? AND reviewer IS NULL""",
                    (actor, *scope, event, actor))
                if not changed.rowcount:
                    raise PermissionError("independent review required for open event")
            else:
                changed = self.control.execute("""INSERT OR IGNORE INTO incidents
                    VALUES(?,?,?,?,NULL)""", (*scope, event, actor))
                if not changed.rowcount:
                    return "duplicate"
            self.control.execute("UPDATE projects SET epoch=epoch+1 WHERE tenant=? AND project=?", scope)
            return "resolved" if resolve else "frozen"

    def snapshot(self, scope):
        row = self.control.execute("""SELECT version, enabled, mode, epoch,
            EXISTS(SELECT 1 FROM incidents WHERE tenant=? AND project=? AND reviewer IS NULL)
            FROM projects WHERE tenant=? AND project=?""", (*scope, *scope)).fetchone()
        if not row:
            raise PermissionError("unknown project")
        return row

    def current(self, scope):
        version, enabled, mode, epoch, frozen = self.snapshot(scope)
        if self.has_stop():
            from handover_stop import permitted
            permitted(self.control,scope,epoch)
        if enabled != 1 or frozen:
            raise PermissionError("revoked or frozen project")
        return version, mode, epoch

    def open_request(self, scope, request, asset):
        with self.control:
            self.control.execute("BEGIN IMMEDIATE")
            version, mode, epoch = self.current(scope)
            if mode != "auto":
                raise PermissionError("human control")
            reference, = self.control.execute("""SELECT reference FROM manuals
                WHERE tenant=? AND project=? AND version=?""", (*scope, version)).fetchone()
            self.control.execute("INSERT INTO intents VALUES(?,?,?,?,?,'queued',NULL,?)",
                                 (*scope, request, version, asset, epoch))
            return reference

    def intent(self, scope, request):
        row = self.control.execute("""SELECT version, asset, status, receipt FROM intents
            WHERE tenant=? AND project=? AND request=?""", (*scope, request)).fetchone()
        if row is None:
            raise LookupError(request)
        return row

    def allowed(self, scope, request, version):
        current = self.current(scope)
        issued, = self.control.execute("""SELECT epoch FROM intents
            WHERE tenant=? AND project=? AND request=?""", (*scope, request)).fetchone()
        return matches_grant(version, issued, current)

    def submit(self, scope, request, lost_reply=False):
        with self.control:
            self.control.execute("BEGIN IMMEDIATE")
            self.current(scope)
            version, asset, state, receipt = self.intent(scope, request)
            if state != "queued":
                return state
            if not self.allowed(scope, request, version):
                return "hold"
            self.control.execute("""UPDATE intents SET status='pending'
                WHERE tenant=? AND project=? AND request=?""", (*scope, request))
        return self._deliver(scope, request, lost_reply)

    def _deliver(self, scope, request, lost_reply):
        # Serialize policy changes with the local tool commit. Pending survives
        # a crash before or after that independent commit. Never resend on restart.
        with self.control:
            self.control.execute("BEGIN IMMEDIATE")
            version, asset, state, _ = self.intent(scope, request)
            if state != "pending":
                return state
            try:
                allowed = self.allowed(scope, request, version)
            except PermissionError:
                allowed = False
            if not allowed:
                self.control.execute("""UPDATE intents SET status='hold'
                    WHERE tenant=? AND project=? AND request=?""", (*scope, request))
                return "hold"
            with self.tool:
                cursor = self.tool.execute("""INSERT INTO tickets(tenant,project,request,version,asset)
                    VALUES(?,?,?,?,?)""", (*scope, request, version, asset))
        if lost_reply:
            raise TimeoutError("reply lost after durable write")
        return self.confirm(scope, request, cursor.lastrowid)

    def confirm(self, scope, request, receipt):
        with self.control:
            self.control.execute("BEGIN IMMEDIATE")
            self.current(scope)
            version, asset, state, old = self.intent(scope, request)
            proof = self.tool.execute("""SELECT tenant,project,request,version,asset
                                       FROM tickets WHERE id=?""", (receipt,)).fetchone()
            if type(receipt) is not int or proof != (*scope, request, version, asset):
                raise ValueError("wrong receipt")
            if state == "confirmed" and receipt == old:
                return "duplicate"
            if state != "pending":
                raise ValueError("no pending write")
            self.control.execute("""UPDATE intents SET status='confirmed', receipt=?
                                 WHERE tenant=? AND project=? AND request=?""",
                                 (receipt, *scope, request))
            return "confirmed"

    def reconcile(self, scope, request):
        self.current(scope)
        row = self.tool.execute("""SELECT id FROM tickets
            WHERE tenant=? AND project=? AND request=?""", (*scope, request)).fetchone()
        return self.confirm(scope, request, row[0]) if row else "manual_review"


def drill():
    target, neighbour = ("factory", "east"), ("factory", "west")
    with TemporaryDirectory() as directory:
        with closing(Desk(directory)) as app:
            for scope in (target, neighbour):
                app.configure(scope, "v1")
                assert app.open_request(scope, "repair-1", "pump") == "/".join((*scope, "v1"))
            app.change(target, "v2")
            assert app.submit(target, "repair-1") == "hold"
            app.change(target, "v1", mode="manual")
            assert app.submit(target, "repair-1") == "hold"
            assert app.submit(neighbour, "repair-1") == "confirmed"
            app.change(target, "v1", mode="auto")
            assert app.submit(target, "repair-1") == "hold"
            app.open_request(target, "repair-2", "pump")
            try:
                app.submit(target, "repair-2", lost_reply=True)
            except TimeoutError:
                pass
            else:
                raise AssertionError("missing timeout")
        with closing(Desk(directory)) as app:
            assert app.submit(target, "repair-2") == "pending"
            assert app.reconcile(target, "repair-2") == "confirmed"
            assert app.reconcile(target, "repair-2") == "duplicate"
            rows = app.tool.execute("SELECT tenant, project, count(*) FROM tickets GROUP BY 1,2").fetchall()
            assert rows == [(*target, 1), (*neighbour, 1)]
            return dict(tickets=rows, version_mismatch="held", manual_scope=target,
                        delivery="confirmed_after_restart", auto_promote=False)


if __name__ == "__main__":
    print(json.dumps(drill()))
