"""An opt-in source ledger for closed-pair recovery. No external effects before publication."""
from contextlib import contextmanager
from pathlib import Path
import sqlite3
from time import monotonic_ns

from engine_path import expected
from handoff_store import Ledger
from slot_protocol import sha
from slot_review import need


class Confirmed(Ledger):
    """Keep the post-commit deadline check with its own durable accounting witness."""
    def __init__(self,path,scope,keys,create):
        super().__init__(path,scope,keys,"writer")
        try:
            if create:
                self.db.execute("CREATE TABLE proof(k TEXT PRIMARY KEY, completed INTEGER, deadline INTEGER, receipt TEXT)")
            else:
                self.db.execute("SELECT k,completed,deadline,receipt FROM proof LIMIT 0")
        except Exception:
            self.close()
            raise

    def deliver(self,key,i,body,until):
        result = super().deliver(key,i,body,until)
        if result["state"]=="accept":
            done = result["finished"]
            proof = sha([self.scope,key,result["consumed"],body,done,until])
            with self.db:
                self.db.execute("INSERT INTO proof VALUES(?,?,?,?)",(key,done,until,proof))
        elif result["state"]=="repeat":
            need(self.db.execute("SELECT 1 FROM proof WHERE k=?",(key,)).fetchone(),
                 "unconfirmed stage, close and reconcile")
        result["accounted"] = monotonic_ns()
        return result

    def read_closed(self):
        need(self.db.execute("SELECT closed FROM binding WHERE id=1").fetchone()==(1,),"open partition")
        proofs = {k:(done,until,digest) for k,done,until,digest in self.db.execute("SELECT * FROM proof")}
        accepted,uncertain = [],[]
        for key,stamp,body in self.db.execute("SELECT * FROM finished ORDER BY k"):
            need(key in self.eligible and body==expected(int(key.split("/")[-1])),"wrong result")
            if key not in proofs:
                uncertain.append(key)
                continue
            done,until,digest = proofs.pop(key)
            need(0<stamp<=done and (until is None or done<until) and
                 digest==sha([self.scope,key,stamp,body,done,until]),"invalid completion")
            accepted.append([key,stamp,body])
        need(not proofs,"orphaned completion")
        return accepted,uncertain

    def seal(self):
        with self.db:
            self.db.execute("UPDATE binding SET closed=1")
        return self.read_closed()[0]


@contextmanager
def pair(root,order,attempt,keys,create=False):
    """Caller retains the attempt ID independently and fences the old writer before recovery."""
    need(bool(order) and bool(attempt) and len(keys)==len(set(keys)),"bad order")
    groups = [[k for k in keys if (int(k.split("/")[-1])%16==0)==role] for role in (False,True)]
    paths = [Path(root).absolute()/name for name in ("ordinary.db","priority.db")]
    need(all(groups) and all(p.is_file()!=create for p in paths),"missing or existing partition")
    identity = sha([order,attempt,sorted(keys)])
    stores = []
    try:
        for index,(p,group) in enumerate(zip(paths,groups)):
            if not create:
                # Refuse an empty database instead of letting initialization repair it.
                with_db = sqlite3.connect(p.as_uri()+"?mode=rw",uri=True)
                try:
                    need(with_db.execute("PRAGMA quick_check").fetchall()==[("ok",)] and
                         with_db.execute("SELECT count(*) FROM binding").fetchone()==(1,),"bad partition")
                    with_db.execute("SELECT * FROM finished LIMIT 0")
                    with_db.execute("SELECT * FROM proof LIMIT 0")
                finally:
                    with_db.close()
            stores.append(Confirmed(p,sha([identity,index]),group,create))
        yield stores
    finally:
        for store in stores:
            store.close()


def reconcile(stores,order,attempt,keys):
    identity = sha([order,attempt,sorted(keys)])
    need([s.scope for s in stores]==[sha([identity,i]) for i in range(2)],"mixed attempts")
    need(len(stores)==2 and stores[0].eligible.isdisjoint(stores[1].eligible) and
         stores[0].eligible|stores[1].eligible==set(keys),"wrong assignment")
    parts = [s.read_closed() for s in stores]
    accepted = sorted(item for rows,_ in parts for item in rows)
    held = sorted(k for _,waiting in parts for k in waiting)
    served = {item[0] for item in accepted}
    return dict(accepted=accepted,unconfirmed=held,pending=sorted(set(keys)-served),
                partitions=[s.scope for s in stores],release=False)
