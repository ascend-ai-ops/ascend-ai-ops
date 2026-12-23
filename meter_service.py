"""Lab-only independent meter. A receipt acknowledges durable storage, not settlement."""
from contextlib import closing
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import re
import sqlite3
import sys

from meter_volume import Binding, Fenced, authorize, connect


def canonical(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False)


def validate(m):
    keys = {"tenant","order","run","event","name","lease_id","owner","compute","storage",
            "step","digest","units","reverses"}
    if type(m)!=dict or set(m)!=keys or (m["tenant"],m["order"])!=("blue","train-1"):
        raise ValueError("scope or fields")
    if any(type(m[k])!=int or m[k]<=0 for k in ("compute","storage","step")):
        raise ValueError("generation")
    if (type(m["units"])!=int or m["units"] not in (1,-1)
            or any(type(m[k])!=str for k in keys-{"compute","storage","step","units"})
            or not re.fullmatch("[a-zA-Z0-9-]{1,80}",m["run"])
            or not re.fullmatch("[1-9][0-9]{0,15}",m["owner"])
            or not re.fullmatch("[0-9a-f]{64}",m["digest"])
            or not all(re.fullmatch("[0-9a-f]{32}",m[k]) for k in ("lease_id","name"))):
        raise ValueError("bad event")
    prefix = "charge-" if m["units"]==1 else "credit-"
    if m["event"]!=prefix+m["name"] or m["reverses"]!=("" if m["units"]==1 else "charge-"+m["name"]):
        raise ValueError("event binding")


def init(path):
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS received(
            run TEXT, event TEXT, body TEXT NOT NULL, PRIMARY KEY(run,event));
        CREATE TABLE IF NOT EXISTS deliveries(run TEXT, event TEXT, disposition TEXT);
        """)


def accept(path,message,before_commit=None):
    validate(message)
    body = canonical(message)
    key = message["run"],message["event"]
    with closing(connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        authorize(path,db)
        old = db.execute("SELECT body FROM received WHERE run=? AND event=?",key).fetchone()
        if not old:
            db.execute("INSERT INTO received VALUES(?,?,?)",(*key,body))
            result = "inserted"
        else:
            result = "duplicate" if old[0]==body else "conflict"
        db.execute("INSERT INTO deliveries VALUES(?,?,?)",(*key,result))
        if before_commit:
            before_commit(message,result)
    return dict(run=key[0],event=key[1],result=result)


def snapshot(path,run):
    with closing(connect(path)) as db, db:
        db.execute("BEGIN")
        authorize(path,db)
        events = [json.loads(x) for x, in db.execute(
            "SELECT body FROM received WHERE run=? ORDER BY rowid",(run,))]
        visits = [list(row) for row in db.execute(
            "SELECT event,disposition FROM deliveries WHERE run=? ORDER BY rowid",(run,))]
    return dict(events=events,visits=visits)


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def send(self,obj,code=200):
        raw = canonical(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type","application/json")
        self.send_header("Content-Length",str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self):
        try:
            size = int(self.headers.get("Content-Length","0"))
            if self.path!="/receive" or not 0<size<=4096:
                raise ValueError("invalid request")
            message = json.loads(self.rfile.read(size))
            reply = accept(self.server.store,message,self.server.before_commit)
        except (Fenced,sqlite3.Error):
            self.send({"ready":False},503)
            return
        except ValueError:
            self.send({},400)
            return
        if self.server.after_commit:
            self.server.after_commit(message,reply["result"])
        if reply["result"]=="inserted":
            self.server.inserts += 1
            if self.server.inserts==self.server.lose_at:
                self.close_connection = True
                return
        self.send(reply,409 if reply["result"]=="conflict" else 200)

    def do_GET(self):
        try:
            self.read_store()
        except (Fenced,sqlite3.Error):
            self.send({"ready":False},503)

    def read_store(self):
        if self.path=="/ready":
            store = self.server.store
            self.send(store.ready() if isinstance(store,Binding) else {"ready":True})
        elif re.fullmatch("/snapshot/[a-zA-Z0-9-]{1,80}",self.path):
            self.send(snapshot(self.server.store,self.path.split("/")[-1]))
        else:
            self.send({},404)


def server(path,host,port,lose_at=None):
    if isinstance(path,Binding):
        path.ready()
    else:
        init(path)
        with closing(connect(path)) as db, db:
            db.execute("BEGIN")
            authorize(path,db)
    srv = HTTPServer((host,port),Handler)
    srv.store = path
    srv.inserts = 0
    srv.before_commit = srv.after_commit = None
    srv.lose_at = lose_at
    return srv


if __name__=="__main__":
    with server(sys.argv[1],"0.0.0.0",8127,lose_at=5) as srv:
        srv.serve_forever()
