"""Project-scoped rollout with durable synthetic tool receipts."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory


class Desk:
    def __init__(self, directory):
        self.control = sqlite3.connect(Path(directory) / "control.db")
        self.tool = sqlite3.connect(Path(directory) / "repair.db")
        self.control.executescript("""
            CREATE TABLE IF NOT EXISTS projects (
              tenant TEXT, project TEXT, version TEXT, enabled INTEGER, mode TEXT,
              PRIMARY KEY(tenant,project));
            CREATE TABLE IF NOT EXISTS manuals (
              tenant TEXT, project TEXT, version TEXT, reference TEXT,
              PRIMARY KEY(tenant,project,version));
            CREATE TABLE IF NOT EXISTS intents (
              tenant TEXT, project TEXT, request TEXT, version TEXT, asset TEXT,
              status TEXT, receipt INTEGER, PRIMARY KEY(tenant,project,request));
        """)
        with self.tool:
            self.tool.execute("""CREATE TABLE IF NOT EXISTS tickets (
              id INTEGER PRIMARY KEY, tenant TEXT, project TEXT, request TEXT,
              version TEXT, asset TEXT, UNIQUE(tenant,project,request))""")

    def close(self):
        self.control.close()
        self.tool.close()

    def configure(self, scope, version):
        with self.control:
            self.control.execute("INSERT INTO projects VALUES(?,?,?,1,'auto')", (*scope, version))
            for index in ("v1", "v2"):
                self.control.execute("INSERT INTO manuals VALUES(?,?,?,?)",
                                     (*scope, index, "/".join((*scope, index))))

    def change(self, scope, version, enabled=True, mode="auto"):
        with self.control:
            self.control.execute("""UPDATE projects SET version=?, enabled=?, mode=?
                                  WHERE tenant=? AND project=?""", (version, enabled, mode, *scope))

    def current(self, scope):
        row = self.control.execute("""SELECT version, enabled, mode FROM projects
                                    WHERE tenant=? AND project=?""", scope).fetchone()
        if not row or not row[1]:
            raise PermissionError("revoked or unknown project")
        return row[0], row[2]

    def open_request(self, scope, request, asset):
        with self.control:
            version, mode = self.current(scope)
            if mode != "auto":
                raise PermissionError("human control")
            reference, = self.control.execute("""SELECT reference FROM manuals
                WHERE tenant=? AND project=? AND version=?""", (*scope, version)).fetchone()
            self.control.execute("INSERT INTO intents VALUES(?,?,?,?,?,'queued',NULL)",
                                 (*scope, request, version, asset))
            return reference

    def intent(self, scope, request):
        row = self.control.execute("""SELECT version, asset, status, receipt FROM intents
            WHERE tenant=? AND project=? AND request=?""", (*scope, request)).fetchone()
        if row is None:
            raise LookupError(request)
        return row

    def submit(self, scope, request, lost_reply=False):
        with self.control:
            self.control.execute("BEGIN IMMEDIATE")
            current, mode = self.current(scope)
            version, asset, state, receipt = self.intent(scope, request)
            if state != "queued":
                return state
            if version != current or mode != "auto":
                return "hold"
            self.control.execute("""UPDATE intents SET status='pending'
                WHERE tenant=? AND project=? AND request=?""", (*scope, request))
        # The service commits independently of the caller's confirmation.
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
            app.change(target, "v1")
            try:
                app.submit(target, "repair-1", lost_reply=True)
            except TimeoutError:
                pass
            else:
                raise AssertionError("missing timeout")
        with closing(Desk(directory)) as app:
            assert app.submit(target, "repair-1") == "pending"
            assert app.reconcile(target, "repair-1") == "confirmed"
            assert app.reconcile(target, "repair-1") == "duplicate"
            rows = app.tool.execute("SELECT tenant, project, count(*) FROM tickets GROUP BY 1,2").fetchall()
            assert rows == [(*target, 1), (*neighbour, 1)]
            return dict(tickets=rows, version_mismatch="held", manual_scope=target,
                        delivery="confirmed_after_restart", auto_promote=False)


if __name__ == "__main__":
    print(json.dumps(drill()))
