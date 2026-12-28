"""Ledger for a synthetic work-order controller. It cannot open the recipient database."""
from hashlib import sha256
import json
from pathlib import Path
import sqlite3


def digest(data):
    return sha256(json.dumps(data,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def require(check,reason):
    if not check:
        raise ValueError(reason)


class Book:
    def __init__(self,path,run,create=False):
        path = Path(path).resolve()
        if create:
            path.touch(exist_ok=False)
        self.db = sqlite3.connect(path.as_uri()+"?mode=rw",uri=True)
        self.db.execute("PRAGMA synchronous=FULL")
        if create:
            self.db.executescript("""
              CREATE TABLE session(run TEXT PRIMARY KEY);
              CREATE TABLE state(run TEXT,epoch INTEGER,store TEXT UNIQUE,seal TEXT,origin TEXT NOT NULL,PRIMARY KEY(epoch));
              CREATE TABLE orders(id TEXT,epoch INTEGER,body TEXT,phase TEXT,ticket INTEGER,
                          PRIMARY KEY(id,epoch),UNIQUE(epoch,ticket));
              CREATE TABLE review(id TEXT PRIMARY KEY,decision TEXT UNIQUE,verdict TEXT);
              CREATE TABLE posted(id TEXT PRIMARY KEY,epoch INTEGER,store TEXT,ticket INTEGER,
                          UNIQUE(store,ticket));
            """)
            with self.db:
                self.db.execute("INSERT INTO session VALUES(?)",(run,))
        if self.db.execute("SELECT run FROM session").fetchall()!=[(run,)]:
            self.db.close()
            raise ValueError("changed run")
        self.run = run

    def close(self):
        self.db.close()

    def _intact(self,epoch):
        """Recheck the complete pinned batch inside the caller's write transaction."""
        batch = self.db.execute("SELECT store,seal FROM state WHERE run=? AND epoch=?",
                                (self.run,epoch)).fetchone()
        if not batch or not batch[1]:
            return False
        store,seal = batch
        try:
            rows = [[key,digest(json.loads(body)),ticket] for key,body,ticket in self.db.execute(
                "SELECT id,body,ticket FROM orders WHERE epoch=? ORDER BY id",(epoch,))]
            return digest([store,["blue","desk",epoch],rows]) == seal
        except (TypeError,ValueError):
            return False

    def _approved_retries(self):
        """Only the epoch may change between the original and its authorized retry."""
        approved = self.db.execute("""SELECT o.body FROM orders o JOIN review USING(id)
            WHERE epoch=1 AND phase='approved' AND ticket IS NULL AND verdict='retry'
              AND decision IS NOT NULL AND decision!='' ORDER BY id""")
        expected = [json.loads(row[0]) for row in approved]
        for order in expected:
            order[3] = 2
        return expected

    def _retry_basis(self,key,store,order):
        """Bind the actual claim to the original closed batch and its specific decision."""
        if not self._intact(1):
            return None
        expected = {o[2]:digest(o) for o in self._approved_retries()}
        if expected.get(key)!=digest(order):
            return None
        ref, = self.db.execute("SELECT decision FROM review WHERE id=?",(key,)).fetchone()
        seal, = self.db.execute("SELECT seal FROM state WHERE epoch=1").fetchone()
        return digest([self.run,seal,ref,store,order])

    def begin(self,store,orders,origin):
        require(type(origin) is str and len(origin)==64,"missing externally observed owner")
        require(orders and isinstance(store,str) and len(store)==32,"missing recipient")
        epoch = orders[0][3]
        with self.db as db:
            db.execute("BEGIN IMMEDIATE")
            if epoch==1:
                require(not db.execute("SELECT * FROM state").fetchone(),"already provisioned")
            elif epoch==2:
                require(self._intact(1),"incomplete original inventory")
                require(sorted(orders)==self._approved_retries(),"outside reviewed retry list")
            else:
                raise ValueError("invalid epoch")
            db.execute("INSERT INTO state VALUES(?,?,?,NULL,?)",(self.run,epoch,store,origin))
            for order in orders:
                require(len(order)==7 and order[:2]==["blue","desk"] and order[3]==epoch
                        and type(order[3]) is int and all(type(v)==str and v for i,v in enumerate(order) if i!=3),
                        "wrong scope")
                db.execute("INSERT INTO orders VALUES(?,?,?,'ready',NULL)",(order[2],epoch,json.dumps(order)))

    def claim(self,epoch,key):
        with self.db as db:
            db.execute("BEGIN IMMEDIATE")
            if type(epoch) is not int or epoch not in (1,2):
                return None
            row = db.execute("""SELECT store,body FROM orders JOIN state USING(epoch)
                WHERE epoch=? AND id=? AND phase='ready' AND seal IS NULL""",(epoch,key)).fetchone()
            if not row or db.execute("SELECT 1 FROM orders WHERE id=? AND phase='dispute'",(key,)).fetchone():
                return None
            order = json.loads(row[1])
            if epoch==2:
                basis = self._retry_basis(key,row[0],order)
                if not basis:
                    return None
                db.execute("CREATE TABLE IF NOT EXISTS retry_claim(id TEXT PRIMARY KEY,basis TEXT NOT NULL)")
                if not db.execute("INSERT OR IGNORE INTO retry_claim VALUES(?,?)",(key,basis)).rowcount:
                    return None
            db.execute("UPDATE orders SET phase='unknown' WHERE id=? AND epoch=?",(key,epoch))
            return [row[0],order]

    def seal(self,epoch,manifest,origin):
        """Trusted controller path only. An ordinary reply cannot close a grant."""
        with self.db as db:
            db.execute("BEGIN IMMEDIATE")
            store,previous,owner = db.execute("SELECT store,seal,origin FROM state WHERE epoch=?",(epoch,)).fetchone()
            # Another instance can corroborate an already pinned cut but cannot originate it.
            if previous is None and origin!=owner:
                return False
            if previous is not None and not self._intact(epoch):
                return False
            scope = ["blue","desk",epoch]
            rows = manifest["rows"]
            planned = [[k,digest(json.loads(b))] for k,b in db.execute(
                "SELECT id,body FROM orders WHERE epoch=? ORDER BY id",(epoch,))]
            tickets = [t for _,_,t in rows if t is not None]
            require([[k,b] for k,b,_ in rows]==planned and len(set(tickets))==len(tickets)
                    and all(type(t) is int and t>0 for t in tickets),"invalid inventory")
            seal = digest([store,scope,rows])
            require(manifest==dict(store=store,scope=scope,rows=rows,seal=seal)
                    and previous in (None,seal),"changed closure")
            db.execute("UPDATE state SET seal=? WHERE epoch=?",(seal,epoch))
            for key,_,ticket in rows:
                if ticket is not None:
                    require(db.execute("SELECT phase FROM orders WHERE epoch=? AND id=?",
                                       (epoch,key)).fetchone()!=("ready",),"unclaimed service")
                db.execute("UPDATE orders SET ticket=? WHERE epoch=? AND id=?",(ticket,epoch,key))
            return True

    def observe(self,epoch,key,reply):
        with self.db as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM orders WHERE id=? AND phase='dispute'",(key,)).fetchone():
                return "dispute"
            if not self._intact(epoch):
                return "hold"
            store,seal,body,phase,ticket = db.execute("""SELECT store,seal,body,phase,ticket
                FROM orders JOIN state USING(epoch) WHERE id=? AND epoch=?""",(key,epoch)).fetchone()
            if reply.get("status") in ("no_reply","unavailable","unknown"):
                return "hold"
            expected = dict(store=store,order=json.loads(body),ticket=ticket,
                            status="present" if ticket is not None else "absent",seal=seal)
            if digest(expected)!=digest(reply):
                # Never create a charge from an unsolicited ACK or a different order.
                if reply.get("store")==store and reply.get("seal")==seal and reply.get("order")==expected["order"]:
                    db.execute("UPDATE orders SET phase='dispute' WHERE id=? AND epoch=?",(key,epoch))
                    return "dispute"
                return "hold"
            if epoch==2:
                # Keep the sealed ticket even if the approval disappeared in flight. Never
                # reconstruct a missing claim from a later receipt or erase a prior posting.
                basis = self._retry_basis(key,store,expected["order"])
                if (not basis or not db.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='retry_claim'").fetchone()
                        or not db.execute("SELECT 1 FROM retry_claim WHERE id=? AND basis=?",(key,basis)).fetchone()):
                    db.execute("UPDATE orders SET phase='dispute' WHERE id=? AND epoch=?",(key,epoch))
                    return "dispute"
            if phase in ("posted","absent","approved","cancelled"):
                return "duplicate"
            require(phase in ("unknown","ready"),"invalid phase")
            if ticket is not None:
                db.execute("INSERT INTO posted VALUES(?,?,?,?)",(key,epoch,store,ticket))
            result = "posted" if ticket is not None else "absent"
            db.execute("UPDATE orders SET phase=? WHERE id=? AND epoch=?",(result,key,epoch))
            return result

    def decide(self,key,epoch,seal,ref,action,actor,reviewer):
        """Simulated two-role decision scoped to the old work order, never a new dispatch."""
        with self.db as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("""SELECT phase,seal,ticket FROM orders JOIN state USING(epoch)
                       WHERE id=? AND epoch=?""",(key,epoch)).fetchone()
            if (epoch!=1 or not seal or row!=("absent",seal,None) or not self._intact(epoch)
                    or action not in ("retry","cancel")
                    or (actor,reviewer)!=("ops","owner") or not ref):
                return "denied"
            db.execute("INSERT INTO review VALUES(?,?,?)",(key,ref,action))
            outcome = "approved" if action=="retry" else "cancelled"
            db.execute("UPDATE orders SET phase=? WHERE id=? AND epoch=?",(outcome,key,epoch))
            return outcome

    def snapshot(self):
        return {name:[list(r) for r in self.db.execute(query)] for name,query in (
            ("phases","SELECT id,epoch,phase,ticket FROM orders ORDER BY epoch,id"),
            ("reviews","SELECT id,decision,verdict FROM review ORDER BY id"),
            ("units","SELECT * FROM posted ORDER BY id"),
            ("grants","SELECT run,epoch,store,seal FROM state ORDER BY epoch"))}
