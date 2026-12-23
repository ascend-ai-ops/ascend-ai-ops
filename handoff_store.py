"""A batch is billable only at the local delivery boundary. No external side effects."""
import sqlite3
from time import monotonic_ns as clock

from engine_path import expected
from slot_protocol import sha


class Ledger:
    def __init__(self,path,scope,eligible,mode=None):
        # One writer owns each connection during a window. The main thread
        # opens and seals it only outside the executor's lifetime.
        self.db = sqlite3.connect(path,check_same_thread=mode not in ("writer","standby"))
        if mode:
            journal = "DELETE" if mode=="inline" else "WAL"
            self.journal = self.db.execute("PRAGMA journal_mode="+journal).fetchone()[0]
            self.db.execute("PRAGMA synchronous=FULL")
            self.sync = self.db.execute("PRAGMA synchronous").fetchone()[0]
        self.scope = scope
        self.eligible = frozenset(eligible)
        binding = sha([scope,sorted(self.eligible)])
        with self.db:
            self.db.execute("CREATE TABLE IF NOT EXISTS binding(id INTEGER PRIMARY KEY, scope TEXT, closed INTEGER)")
            self.db.execute("CREATE TABLE IF NOT EXISTS finished(k TEXT PRIMARY KEY,stamp INTEGER,body TEXT)")
            self.db.execute("INSERT OR IGNORE INTO binding VALUES(1,?,0)",(binding,))
        if self.db.execute("SELECT scope FROM binding").fetchone()!=(binding,):
            self.db.close()
            raise ValueError("mixed orders")

    def accept(self,scope,key,i,body,until=None):
        if scope!=self.scope or key not in self.eligible or key.split("/")[-1]!=str(i):
            raise ValueError("not granted")
        if body!=expected(i):
            raise ValueError("bad answer")
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if self.db.execute("SELECT closed FROM binding").fetchone()[0]:
                raise ValueError("ledger closed")
            prior = self.db.execute("SELECT stamp,body FROM finished WHERE k=?",(key,)).fetchone()
            if prior:
                if prior[1]!=body:
                    raise ValueError("conflict")
                return "repeat",prior[0]
            stamp = clock()
            if until is not None and stamp>=until:
                return "discard",stamp
            self.db.execute("INSERT INTO finished VALUES(?,?,?)",(key,stamp,body))
        return "accept",stamp

    def deliver(self,key,i,body,until):
        started = clock()
        state,stamp = self.accept(self.scope,key,i,body,until)
        finished = clock()
        if state=="accept" and until is not None and finished>=until:
            # Nothing leaves the single writer until this decision. The
            # handover reader only accepts a successfully sealed ledger.
            with self.db:
                removed = self.db.execute("DELETE FROM finished WHERE k=? AND stamp=?",(key,stamp))
                if removed.rowcount!=1:
                    raise ValueError("lost staged receipt")
            state = "discard"
        return dict(state=state,consumed=stamp,writing=started,finished=finished)

    def seal(self):
        with self.db:
            self.db.execute("UPDATE binding SET closed=1")
        return [list(r) for r in self.db.execute("SELECT k,stamp,body FROM finished ORDER BY k")]

    def close(self):
        self.db.close()
