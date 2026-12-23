"""Isolated drill endpoints. Promotion is intentionally absent from the HTTP service."""
from functools import partial
from http.client import HTTPConnection, HTTPException
from http.server import HTTPServer
import json
from pathlib import Path
import sqlite3
import sys
from time import sleep, monotonic

from fork_journal import backup, commit, create, head, inspect, snapshot, sync
from meter_node import reply
from meter_service import Handler, canonical, validate
from meter_volume import Fenced

STORE = "/store/data.db"
FAILURES = (Fenced,OSError,HTTPException,sqlite3.Error)


def post(address,**payload):
    conn = HTTPConnection(address,timeout=2)
    try:
        conn.request("POST","/commit",canonical(payload).encode())
        res = conn.getresponse()
        if res.status!=200:
            raise Fenced("journal unavailable or grant inactive")
        return json.loads(res.read())
    finally:
        conn.close()


class DropReply(Exception):
    pass


class Journal(Handler):
    def request_body(self,path):
        size = int(self.headers.get("Content-Length","0"))
        if self.path!=path or not 0<size<=8192:
            raise ValueError("request")
        return json.loads(self.rfile.read(size))

    def do_POST(self):
        try:
            self.send(commit(STORE,**self.request_body("/commit")))
        except FAILURES:
            self.send({"ready":False},503)
        except (TypeError,ValueError):
            self.send({},400)

    def do_GET(self):
        self.send({},404)


class Replica(Journal):
    def do_GET(self):
        try:
            rows = self.server.sync()
            if self.path=="/ready":
                self.send(dict(head=head(rows),ready=True))
            elif self.path.startswith("/snapshot/"):
                self.send(snapshot(rows,self.path.split("/")[-1]))
            else:
                self.send({},404)
        except FAILURES:
            self.send({"ready":False},503)

    def do_POST(self):
        try:
            msg = self.request_body("/receive")
            validate(msg)
            primary = self.server.epoch==1
            if primary and msg["run"].endswith("-probe"):
                rows = self.server.sync()
                reply(dict(point="preflight",head=head(rows),message=msg))
                end = monotonic()+18
                while not Path("/tmp/resume").exists():
                    if monotonic()>end:
                        raise TimeoutError("barrier")
                    sleep(.05)
                reply(dict(point="resumed"))

            def crash(response):
                if primary and response["head"][0]==7:
                    reply(dict(point="lost",head=response["head"]))
                    raise DropReply

            rows = self.server.sync(message=msg,after=crash)
            if primary and len(rows)==6:
                backup(STORE,"/store/seed.db")
                reply(dict(point="seed",head=head(rows)))
            result = rows[-1][-1]
            self.send(dict(run=msg["run"],event=msg["event"],result=result),
                      409 if result=="conflict" else 200)
        except DropReply:
            self.close_connection = True
        except FAILURES:
            self.send({"ready":False},503)
        except (TypeError,ValueError):
            self.send({},400)


if __name__=="__main__":
    mode,book,*args = sys.argv[1:]
    if mode=="init":
        create(STORE,book,primary=True)
    elif mode=="empty":
        create(STORE,book)
    elif mode=="dump":
        reply(inspect(STORE,book))
    elif mode=="serve":
        with HTTPServer(("0.0.0.0",8128 if not args else 8127),Replica if args else Journal) as srv:
            if args:
                address,writer,epoch = args
                srv.epoch = int(epoch)
                srv.sync = partial(sync,STORE,book,writer,srv.epoch,partial(post,address))
            reply(dict(point="started",head=head(inspect(STORE,book))))
            srv.serve_forever()
    else:
        raise SystemExit("unknown mode")
