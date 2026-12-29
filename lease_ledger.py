"""Single-host training receipts. One managed order and one logical slot per drill."""
from hashlib import sha256
import json
from time import monotonic_ns
from uuid import uuid4
from tenant_drill import JOB

SCOPE = (JOB.tenant, JOB.number)


class Ledger:
    def __init__(self, desk, clock=monotonic_ns):
        self.desk = desk
        self.db = desk.control
        self.clock = clock
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS leases (
              token TEXT PRIMARY KEY, owner TEXT, epoch INTEGER, until_ns INTEGER, closed TEXT);
            CREATE UNIQUE INDEX IF NOT EXISTS one_slot ON leases((1)) WHERE closed IS NULL;
            CREATE TABLE IF NOT EXISTS progress (
              step INTEGER PRIMARY KEY, token TEXT, digest TEXT, payload BLOB);
        """)

    def issue(self, owner, ttl_ns):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            return self.issue_locked(owner,ttl_ns)

    def issue_locked(self, owner, ttl_ns):
        if not self.db.in_transaction:
            raise RuntimeError("lease transaction required")
        if not owner or type(ttl_ns) is not int or ttl_ns <= 0:
            raise ValueError("invalid lease")
        _, mode, epoch = self.desk.current(SCOPE)
        if mode != "auto":
            raise PermissionError("manual")
        if self.db.execute("SELECT 1 FROM leases WHERE closed IS NULL").fetchone():
            raise RuntimeError("unreleased slot")
        token = uuid4().hex
        self.db.execute("INSERT INTO leases VALUES(?,?,?,?,NULL)",
                        (token, owner, epoch, self.clock()+ttl_ns))
        return token

    def close(self, token, owner):
        with self.db:
            if not self.db.execute("""UPDATE leases SET closed='released'
                    WHERE token=? AND owner=? AND closed IS NULL""", (token, owner)).rowcount:
                raise PermissionError("wrong or closed lease")

    def _check(self, token, owner):
        _, mode, epoch = self.desk.current(SCOPE)
        row = self.db.execute("""SELECT epoch, until_ns FROM leases
            WHERE token=? AND owner=? AND closed IS NULL""", (token, owner)).fetchone()
        if mode != "auto" or not row or row[0] != epoch or self.clock() >= row[1]:
            raise PermissionError("stale lease")
        return epoch

    def read(self, token, owner):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            self._check(token, owner)
            row = self.db.execute("SELECT step,digest,payload FROM progress ORDER BY step DESC LIMIT 1").fetchone()
            if not row:
                return 0, None
            step, digest, payload = row
            if sha256(payload).hexdigest() != digest:
                raise ValueError("damaged checkpoint")
            return step, payload

    def commit(self, token, owner, step, payload, *, feedback=None):
        if type(step) is not int or step <= 0 or not isinstance(payload, bytes) or not payload:
            raise ValueError("bad update")
        digest = sha256(payload).hexdigest()
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            epoch = self._check(token, owner)
            if feedback is not None:
                binding = feedback["binding"]
                if (binding["owner"], binding["epoch"], binding["step"], feedback["checkpoint_sha256"]) != (
                        owner, epoch, step, digest):
                    raise ValueError("feedback does not belong to this commit")
                body = json.dumps(feedback, sort_keys=True, separators=(",", ":"), allow_nan=False)
                receipt = sha256(body.encode()).hexdigest()
                self.db.execute("""CREATE TABLE IF NOT EXISTS policy_feedback (
                    step INTEGER PRIMARY KEY REFERENCES progress(step), receipt TEXT, body TEXT)""")
            current, = self.db.execute("SELECT coalesce(max(step),0) FROM progress").fetchone()
            if current == step and self.db.execute(
                    "SELECT 1 FROM progress WHERE step=? AND token=? AND digest=?",
                    (step, token, digest)).fetchone():
                if feedback is not None and self.db.execute(
                        "SELECT receipt FROM policy_feedback WHERE step=?", (step,)).fetchone() != (receipt,):
                    raise ValueError("conflicting training feedback")
                return "duplicate"
            if step != current+1:
                raise ValueError("out of order or conflicting update")
            self.db.execute("INSERT INTO progress VALUES(?,?,?,?)", (step, token, digest, payload))
            if feedback is not None:
                self.db.execute("INSERT INTO policy_feedback VALUES(?,?,?)", (step, receipt, body))
            return "committed"

    def feedback_receipts(self):
        return [dict(step=step, sha256=receipt, feedback=json.loads(body))
                for step, receipt, body in self.db.execute(
                    "SELECT step,receipt,body FROM policy_feedback ORDER BY step")]

    def receipts(self):
        return self.db.execute("""SELECT step,owner,epoch,digest FROM progress
            JOIN leases USING(token) ORDER BY step""").fetchall()
