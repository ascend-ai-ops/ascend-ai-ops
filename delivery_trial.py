"""Local HTTP fault lab. Separate server, downloader, and reconciliation processes."""
from contextlib import closing
from hashlib import sha256
from http.client import HTTPConnection, IncompleteRead, RemoteDisconnected
from http.server import HTTPServer
import json
import os
from pathlib import Path
import sqlite3
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic_ns
from uuid import uuid4

from delivery_book import expect, initialize, recover, reconcile, existing, save
from site_path import read_object
from site_guard import Handler, audit, setup, transition

PAYLOAD = Path(__file__).resolve().parent/"examples/fork-51300143809.json"


def kill():
    os.kill(os.getpid(),signal.SIGKILL)


def serve(fault):
    class Endpoint(Handler):
        def respond(self,code,data):
            if code==200 and fault=="after_commit":
                kill()
            if code==200:
                with closing(existing("issuer.db")) as db:
                    tracking, = db.execute("SELECT tracking FROM issuer WHERE key=?",
                                           (self.headers["X-Lab-Read"],)).fetchone()
                self.send_response(code)
                self.send_header("X-Delivery",tracking)
                self.send_header("Content-Length",str(len(data)))
                self.end_headers()
                if fault=="mid_body":
                    self.wfile.write(data[:4096])
                    self.wfile.flush()
                    kill()
                self.wfile.write(data)
            else:
                super().respond(code,data)
    with HTTPServer(("127.0.0.1",0),Endpoint) as srv:
        srv.database,srv.receipt = "endpoint.db",PAYLOAD
        srv.timeout = 12
        print(srv.server_port,flush=True)
        srv.handle_request()


def download(seq,key,port,fault):
    conn = HTTPConnection("127.0.0.1",port,timeout=6)
    try:
        conn.request("GET","/receipt",headers={"X-Lab-Read":key})
        reply = conn.getresponse()
        body = read_object(reply)
        if reply.status==200:
            save("client.db",seq,reply.getheader("X-Delivery"),body)
            if fault=="client_saved":
                kill()
        return [reply.status,len(body)]
    except RemoteDisconnected:
        return [0,0]
    except IncompleteRead as error:
        return [0,len(error.partial)]
    finally:
        conn.close()


def exchange(seq,key,fault):
    cmd = [sys.executable,"-B",str(Path(__file__).resolve())]
    with subprocess.Popen(cmd+["serve",fault],stdout=subprocess.PIPE,text=True) as server:
        port = int(server.stdout.readline())
        receiver = subprocess.run(cmd+["receive"],text=True,input=json.dumps([seq,key,port,fault]),
                                  stdout=subprocess.PIPE,timeout=12)
        server.wait(timeout=15)
        return dict(fault=fault,server=server.returncode,client=receiver.returncode,
                    reply=json.loads(receiver.stdout) if receiver.stdout else None)


def experiment():
    body = PAYLOAD.read_bytes()
    obj = sha256(body).hexdigest()
    setup("endpoint.db")
    initialize("client.db","invoice.db")
    with closing(sqlite3.connect("issuer.db")) as db, db:
        db.execute("CREATE TABLE issuer(seq INTEGER PRIMARY KEY,key TEXT UNIQUE,tracking TEXT UNIQUE)")
    probes = []
    for seq,fault in enumerate(("normal","after_commit","mid_body","client_saved"),1):
        tracking,key = uuid4().hex,uuid4().hex
        with closing(existing("issuer.db")) as db, db:
            db.execute("INSERT INTO issuer VALUES(?,?,?)",(seq,key,tracking))
        expect("client.db",seq,tracking,obj,len(body))
        expiry = monotonic_ns()+45_000_000_000
        transition("endpoint.db",seq,"reserve",key,expected=obj,expires=expiry)
        transition("endpoint.db",seq,"arm",key,expires=expiry)
        first = exchange(seq,key,fault)
        # Deliberately probe the used permit against a new process. No automatic retry policy.
        repeat = exchange(seq,key,"duplicate")
        probes.append([first,repeat])
    orders,endpoint = recover("client.db"),audit("endpoint.db")
    with closing(existing("issuer.db")) as db:
        db.execute("ATTACH DATABASE 'endpoint.db' AS service")
        grants = {str(n):tag for n,tag in db.execute(
            "SELECT i.seq,i.tracking FROM issuer i JOIN service.grants g ON i.seq=g.seq AND i.key=g.key")}
    rounds = [reconcile("invoice.db",orders,grants,endpoint) for _ in range(2)]
    return dict(schema="delivery-v1",run=os.environ.get("GITHUB_RUN_ID","local"),
                commit=os.environ.get("GITHUB_SHA","local"),requests=probes,grants=grants,
                endpoint=endpoint,orders=orders,rounds=rounds,release=False)


def run():
    cwd = Path.cwd()
    with TemporaryDirectory() as root:
        try:
            os.chdir(root)
            return experiment()
        finally:
            os.chdir(cwd)


if __name__=="__main__":
    if sys.argv[1:2]==["serve"]:
        serve(sys.argv[2])
    elif sys.argv[1:2]==["receive"]:
        print(json.dumps(download(*json.load(sys.stdin))))
    else:
        Path("delivery.json").write_text(json.dumps(run()))
