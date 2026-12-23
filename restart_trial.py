"""External fault injector. Does not supply progress, deliveries or counters on restart."""
from contextlib import closing
import json
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys

from file_gate import Grant
from meter_outbox import request
from path_replay import DIGEST

STOPS = ((0,"charge-ack"),(1,"staged"),(1,"credit-in-tx"),(1,"credit-ack"),
         (2,"synced"),(2,"reconciled"),(2,"reply-lost"),(4,"drained"),(5,"indexed"))


def snap(root,run,address):
    with closing(sqlite3.connect(Path(root)/"control.db")) as db:
        def count(table,where="1"):
            return db.execute(f"SELECT count(*) FROM {table} WHERE {where}").fetchone()[0]
        state = db.execute("SELECT status FROM attempts ORDER BY rowid DESC LIMIT 1").fetchone()[0]
        stats = dict(catalog=count("attempts"),state=state,live=count("attempts","status='live'"),
                     out=count("outbox"),sent=count("outbox","sent=1"),
                     active=count("leases","closed IS NULL"),holds=count("holds","drained=0"),
                     files=len(list((Path(root)/"objects").iterdir())))
    inbox = request(address,"/snapshot/"+run)
    return dict(**stats,received=len(inbox["events"]),visits=len(inbox["visits"]))


def exercise(root,run,commit,owners,produce,address,stops=STOPS):
    args = dict(root=str(root),run=run,address=address,owners=owners)
    exits,training,observed = [],[],[]
    command = [sys.executable,"-B",str(Path(__file__).with_name("restart_controller.py"))]
    while True:
        with subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE) as child:
            def send(obj,extra=b""):
                child.stdin.write(json.dumps(obj).encode()+b"\n"+extra)
                child.stdin.flush()
            try:
                send(args)
                while True:
                    raw = child.stdout.readline()
                    if not raw:
                        raise RuntimeError("controller lost")
                    msg = json.loads(raw)
                    if "result" in msg:
                        if child.wait(timeout=10)!=0 or len(exits)!=len(stops):
                            raise RuntimeError("incomplete exercise")
                        return dict(schema="controller-v1",commit=commit,run=run,archive=DIGEST,
                                    exits=exits,training=training,observed=observed,release=False,
                                    **msg["result"])
                    if "train" in msg:
                        i = msg["train"]
                        grant = Grant(**msg["grant"])
                        step,data,source = produce(i%2,grant)
                        training.append([i,grant.owner,step,source,len(data)])
                        send(dict(step=step,size=len(data)),data)
                    elif "review" in msg:
                        observed.append(["approved",msg["review"]])
                        send("approved")
                    else:
                        pair = msg["index"],msg["point"]
                        observed.append(list(pair))
                        if len(exits)<len(stops) and pair==stops[len(exits)]:
                            child.kill()
                            if child.wait(timeout=10)!=-signal.SIGKILL:
                                raise RuntimeError("wrong exit")
                            exits.append(dict(at=list(pair),pid=child.pid,code=child.returncode,
                                              evidence=snap(root,run,address)))
                            break
                        send("go")
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait()
