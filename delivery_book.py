"""CPU lab only. A consumed read permit is not evidence of a complete customer delivery."""
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3


def existing(path):
    return sqlite3.connect(Path(path).resolve().as_uri()+"?mode=rw",uri=True)


def initialize(client,invoice):
    with closing(sqlite3.connect(client)) as db, db:
        db.executescript("""
        CREATE TABLE orders(seq INTEGER PRIMARY KEY, tracking TEXT UNIQUE NOT NULL,
            expected TEXT NOT NULL, size INTEGER NOT NULL);
        CREATE TABLE copies(seq INTEGER PRIMARY KEY, tracking TEXT UNIQUE NOT NULL, body BLOB NOT NULL);
        """)
    initialize_invoice(invoice)


def initialize_invoice(invoice):
    with closing(sqlite3.connect(invoice)) as db, db:
        db.execute("CREATE TABLE posted(seq INTEGER PRIMARY KEY,tracking TEXT UNIQUE NOT NULL,object TEXT)")


def expect(client,seq,tracking,expected,size):
    with closing(existing(client)) as db, db:
        db.execute("INSERT INTO orders VALUES(?,?,?,?)",(seq,tracking,expected,size))


def save(client,seq,tracking,body):
    with closing(existing(client)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        target = db.execute("SELECT tracking,expected,size FROM orders WHERE seq=?",(seq,)).fetchone()
        if target!=(tracking,sha256(body).hexdigest(),len(body)):
            raise ValueError("wrong order or incomplete file")
        db.execute("INSERT INTO copies VALUES(?,?,?)",(seq,tracking,body))


def recover(client):
    """Read back the stored bytes after closing the downloader. No bearer key in evidence."""
    with closing(existing(client)) as db, db:
        db.execute("BEGIN")
        rows = db.execute("""SELECT o.seq,o.tracking,o.expected,o.size,c.tracking,c.body
            FROM orders o LEFT JOIN copies c ON c.seq=o.seq ORDER BY o.seq""")
        return [dict(seq=seq,tracking=tracking,expected=expected,size=size,
                     stored=None if body is None else dict(tracking=actual,size=len(body),
                                                           object=sha256(body).hexdigest()))
                for seq,tracking,expected,size,actual,body in rows]


def reconcile(invoice,orders,grants,endpoint):
    """Require independent request, server and client evidence. Never silently undo a posting."""
    # Check all claims before inserting anything. A UNIQUE index alone lets the first claimant win.
    orders = list(orders)
    counts = Counter(order["seq"] for order in orders)
    owners = defaultdict(set)
    for key,tag in grants.items():
        owners[tag].add(key)
    for order in orders:
        key = str(order["seq"])
        owners[order["tracking"]].add(key)
        if isinstance(order["stored"],dict):
            owners[order["stored"].get("tracking")].add(key)
    result = []
    with closing(existing(invoice)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        for order in orders:
            seq,track,obj = order["seq"],order["tracking"],order["expected"]
            uses = [row for row in endpoint["grants"] if row[0]==seq]
            served = [tick for n,mark,tick in endpoint["trace"] if n==seq and mark=="served"]
            evidence = (counts[seq]==1 and isinstance(track,str) and track and owners[track]=={str(seq)}
                        and len(uses)==1 and uses[0][1]==obj and uses[0][3]=="used"
                        and len(served)==1 and 0<served[0]<uses[0][2]
                        and grants.get(str(seq))==track
                        and order["stored"]==dict(tracking=track,size=order["size"],object=obj))
            old = db.execute("SELECT seq,tracking,object FROM posted WHERE seq=? OR tracking=?",
                             (seq,track)).fetchall()
            if not evidence or (old and old!=[(seq,track,obj)]):
                state = "disputed" if old else "hold"
            elif old:
                state = "unchanged"
            else:
                db.execute("INSERT INTO posted VALUES(?,?,?)",(seq,track,obj))
                state = "posted"
            result.append([seq,state])
        return dict(actions=result,posted=[list(row) for row in db.execute(
            "SELECT * FROM posted ORDER BY seq")])
