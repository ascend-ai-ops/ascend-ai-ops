"""One-use read permissions for a single isolated lab endpoint. No public control API."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sqlite3
import sys
from time import monotonic_ns

STATE = "/tmp/reads.db"
DATA = "/copy/receipt"


def setup(path):
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript("""
            CREATE TABLE grants(seq INTEGER PRIMARY KEY, key TEXT NOT NULL UNIQUE,
              object TEXT, expires INTEGER, state TEXT);
            CREATE TABLE trail(seq INTEGER, action TEXT, tick INTEGER);
        """)


def transition(path,seq,action,key,*,expected=None,expires=None,clock=monotonic_ns,receipt=DATA):
    """Serialize revocation and consumption. Commit the read receipt before sending bytes."""
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        now = clock()
        data = b""
        if action=="reserve":
            if type(seq)!=int or seq<1 or not expected or type(expires)!=int or expires<=now or not key:
                raise ValueError("reservation")
            db.execute("INSERT INTO grants VALUES(?,?,?,?,?)",(seq,key,expected,expires,"pending"))
            mark,code = "reserve",201
        else:
            row = db.execute("SELECT seq,state,expires,object FROM grants WHERE key=?",(key,)).fetchone()
            if not row or (action!="get" and row[0]!=seq):
                return 403,data
            seq,state,deadline,obj = row
            updated = state
            if action=="cancel" and state in ("pending","armed"):
                mark,updated,code = "cancel","cancelled",200
            elif state=="used":
                mark,code = "duplicate",409
            elif state=="cancelled":
                mark,code = "revoked",403
            elif now>=deadline or state=="expired":
                mark,updated,code = "expired","expired",403
            elif action=="arm" and state=="pending":
                if type(expires)!=int or expires<=now or expires>deadline:
                    raise ValueError("invalid or extended deadline")
                db.execute("UPDATE grants SET expires=? WHERE seq=?",(expires,seq))
                mark,updated,code = "arm","armed",200
            elif action=="get" and state=="armed":
                raw = Path(receipt).read_bytes()
                now = clock()
                if now>=deadline:
                    mark,updated,code = "expired","expired",403
                elif sha256(raw).hexdigest()!=obj:
                    mark,updated,code = "changed","cancelled",412
                else:
                    mark,updated,code,data = "served","used",200,raw
            else:
                mark,code = "inactive",403
            db.execute("UPDATE grants SET state=? WHERE seq=?",(updated,seq))
        db.execute("INSERT INTO trail VALUES(?,?,?)",(seq,mark,now))
    return code,data


def audit(path):
    with closing(sqlite3.connect(path)) as db:
        return dict(grants=db.execute("SELECT seq,object,expires,state FROM grants ORDER BY seq").fetchall(),
                    trace=db.execute("SELECT * FROM trail ORDER BY rowid").fetchall())


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def do_GET(self):
        if self.path!="/receipt":
            self.send_error(404)
            return
        code,data = transition(getattr(self.server,"database",STATE),None,"get",
                               self.headers.get("X-Lab-Read"),
                               receipt=getattr(self.server,"receipt",DATA))
        self.respond(code,data)

    def respond(self,code,data):
        self.send_response(code)
        self.send_header("Content-Length",str(len(data)))
        self.end_headers()
        self.wfile.write(data)


if __name__=="__main__":
    mode = sys.argv[1]
    if mode=="serve":
        setup(STATE)
        with ThreadingHTTPServer(("0.0.0.0",8081),Handler) as srv:
            srv.serve_forever()
    elif mode=="audit":
        print(json.dumps(audit(STATE)))
    elif mode=="control":
        print(transition(STATE,**json.load(sys.stdin))[0])
    elif mode=="fetch":
        from probe import fetch
        args = json.load(sys.stdin)
        count = args.pop("count")
        with ThreadPoolExecutor(count) as pool:
            print(json.dumps(list(pool.map(lambda _:fetch(**args),range(count)))))
