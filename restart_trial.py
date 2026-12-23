"""External fault injector. Does not supply progress, deliveries or counters on restart."""
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import signal
from time import monotonic, sleep
import sqlite3
import subprocess
import sys

from file_gate import Grant
from meter_outbox import request
from path_replay import DIGEST

STOPS = ((0,"lease-in-tx"),(0,"assigned"),(0,"charge-ack"),(1,"staged"),(1,"credit-in-tx"),(1,"credit-ack"),
         (2,"result"),(2,"synced"),(2,"reconciled"),(2,"reply-lost"),(4,"drained"),(5,"indexed"))


class LastUpdate:
    """One unacknowledged result per live trainer, never a new run on lookup."""
    def __init__(self):
        self.last = None

    def handle(self,grant,lookup,train):
        if self.last is not None and grant==self.last[0]:
            return self.last[1]
        if lookup:
            return None
        result = train(grant)
        self.last = grant,result
        return result


def snap(root,run,address):
    with closing(sqlite3.connect(Path(root)/"control.db")) as db:
        def count(table,where="1"):
            return db.execute(f"SELECT count(*) FROM {table} WHERE {where}").fetchone()[0]
        state = db.execute("SELECT status FROM attempts ORDER BY rowid DESC LIMIT 1").fetchone()
        stats = dict(catalog=count("attempts"),state=state[0] if state else None,
                     assigned=count("assignments"),dispatched=count("assignments","dispatched=1"),live=count("attempts","status='live'"),
                     out=count("outbox"),sent=count("outbox","sent=1"),
                     active=count("leases","closed IS NULL"),holds=count("holds","drained=0"),
                     files=len(list((Path(root)/"objects").iterdir())))
    # Permit the container supervisor to replace a dead meter. Only re-read a
    # snapshot. Do not repeat any business side effect or extend a resource TTL.
    deadline = monotonic()+6
    while True:
        try:
            inbox = request(address,"/snapshot/"+run)
            break
        except OSError:
            if monotonic()>=deadline:
                raise
            sleep(.08)
    return dict(**stats,received=len(inbox["events"]),visits=len(inbox["visits"]))


def exercise(root,run,commit,owners,produce,address,stops=STOPS):
    args = dict(root=str(root),run=run,address=address,owners=owners)
    exits,training,observed,lookups = [],[],[],[]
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
                    if "hold" in msg:
                        if child.wait(timeout=10)!=0:
                            raise RuntimeError("manual handover failed")
                        raise PermissionError(msg["reason"])
                    if "result" in msg:
                        if child.wait(timeout=10)!=0 or len(exits)!=len(stops):
                            raise RuntimeError("incomplete exercise")
                        return dict(schema="controller-v2",lookups=lookups,commit=commit,run=run,archive=DIGEST,
                                    exits=exits,training=training,observed=observed,release=False,
                                    **msg["result"])
                    if "train" in msg:
                        i = msg["train"]
                        grant = Grant(**msg["grant"])
                        output = produce(i%2,grant,msg["lookup"])
                        if output is None:
                            send(dict(unknown=True))
                            continue
                        step,data,source = output
                        observation = [i,grant.owner,step,source,len(data),sha256(data).hexdigest()]
                        (lookups if msg["lookup"] else training).append(observation)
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
