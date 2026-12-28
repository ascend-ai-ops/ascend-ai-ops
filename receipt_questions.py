"""Generate a client crash challenge from equal service observations. Shadow decisions only."""
from contextlib import closing
from hashlib import sha256
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from itertools import combinations
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic_ns

from checkpoint_client import verified_copy
from checkpoint_lab import evaluate, investigate, label
from delivery_book import existing, expect, initialize, recover, save
from journey_review import audit
from site_guard import Handler, audit as log, setup, transition
from site_path import read_object

RECOVERY_RUN = "51315896049"
RECOVERY_REVISION = "e5a6d8f83ed8f103ba53da707c4889321bd7412b"
RECOVERY_SHA256 = "236ba01255d7c5dd9837e199113d6bad42f34ad056d7811a5d8a0c6c8422301f"


def digest(body):
    return sha256(body).hexdigest()


def audited_source():
    """Read the archived failover and its independent checks without starting a trial."""
    raw = Path(__file__).with_name("examples").joinpath(f"journey-{RECOVERY_RUN}.json").read_bytes()
    if digest(raw)!=RECOVERY_SHA256:
        raise ValueError("order changed")
    data = json.loads(raw)
    return data["journey"], audit(data,RECOVERY_REVISION,RECOVERY_RUN)


def source():
    return audited_source()[0]


def conflicts(flow):
    """Pair trials without using IDs, outcomes or timestamps as predictors."""
    groups = {}
    for n,(event,decision) in enumerate(zip(flow["attempts"],flow["budget"]["decisions"]),1):
        if not event["armed"]:
            continue
        step = event["step"]
        line = flow["lines"][step-1]
        route = event["first"]["decision"]["route"]
        endpoint = flow["endpoints"][step-1]["logs"][route]
        seq = decision["seq"]
        marks = tuple(a for k,a,_ in endpoint["trace"] if k==seq)
        key = (line["event"],line["digest"],line["size"],route,decision["epoch"],marks)
        complete = event["reply"]["orders"][step-1]["stored"] is not None
        groups.setdefault(key,[]).append((n,complete))
    return [dict(windows=[i,j],route=route,size=size,marks=list(marks),
                 vary="client_commit_boundary",anchor="consumer_bytes",write=False)
            for (_,_,size,route,_,marks),cases in groups.items()
            for (i,a),(j,b) in combinations(cases,2) if a!=b and "served" in marks]


def receiver(port,cut):
    """Disposable subprocess. Never returns to the caller on a successful fault injection."""
    def stop(point):
        if point==cut:
            os.kill(os.getpid(),signal.SIGKILL)
    with closing(HTTPConnection("127.0.0.1",port,timeout=4)) as conn:
        conn.request("GET","/receipt",headers={"X-Lab-Read":"one-use"})
        response = conn.getresponse()
        if response.status!=200:
            raise RuntimeError("GET failed")
        body = read_object(response)
    stop("before_save")
    save("receiver.db",1,"training",body)
    stop("after_save")
    with closing(existing("receiver.db")) as db,db:
        db.execute("INSERT INTO replies VALUES(?,?)",("training",digest(body)))
    stop("after_reply")
    raise ValueError("unknown cut")


def trial(server,root,cut,change,body):
    root.mkdir()
    client = root/"receiver.db"
    initialize(client,root/"unused.db")
    obj = digest(body)
    expect(client,1,"training",obj,len(body))
    with closing(existing(client)) as db,db:
        db.execute("CREATE TABLE replies(tracking TEXT PRIMARY KEY, object TEXT)")
    server.database = root/"endpoint.db"
    server.receipt = root/"checkpoint"
    server.receipt.write_bytes(body)
    setup(server.database)
    expires = monotonic_ns()+15_000_000_000
    transition(server.database,1,"reserve","one-use",expected=obj,expires=expires)
    transition(server.database,1,"arm","one-use",expires=expires)
    proc = subprocess.run([sys.executable,"-B",str(Path(__file__).resolve()),"receiver",
                           str(server.server_port),cut],cwd=root,timeout=10)
    if proc.returncode!=-signal.SIGKILL:
        raise RuntimeError("missed crash boundary")
    service = log(server.database)
    used = (service["grants"]==[(1,obj,expires,"used")] and
            [m for _,m,_ in service["trace"]]==["reserve","arm","served"])
    if not used:
        raise ValueError("endpoint control failed")

    def change_copy(phase):
        if change!=phase:
            return
        with closing(existing(client)) as db,db:
            altered = bytes([body[0]^1])+body[1:]
            if db.execute("UPDATE copies SET body=? WHERE seq=1",(altered,)).rowcount!=1:
                raise ValueError("no copy to change")

    change_copy("before_probe")
    with closing(existing(client)) as db:
        ack = db.execute("SELECT * FROM replies").fetchall()==[("training",obj)]
    order = recover(client)[0]
    check = order["stored"]==dict(tracking="training",size=len(body),object=obj)
    change_copy("after_probe")
    # A new consumer reads actual bytes, independently of either predicted hash.
    with closing(existing(client)) as db:
        got = db.execute("SELECT tracking,body FROM copies WHERE seq=1").fetchall()
    # Exercise the exporter's actual last check against the pre-change contract.
    with closing(existing(client)) as db:
        try:
            exported = verified_copy(db,order)
        except ValueError as exc:
            if str(exc) not in ("missing local copy","local copy changed"):
                raise
            exported = None
    if exported is not None and exported!=body:
        raise ValueError("exported incorrect bytes")
    return dict(exported=exported is not None,cut=cut,change=change,exit=proc.returncode,
                observations=dict(used=used,ack=ack,readback=check),
                expected=True,resumed=got==[("training",body)])


def compare(rows,held):
    # A service observation is mandatory. Allow one additional field in both proposals.
    fields = ("used","ack","readback")
    base = investigate(rows,("used","ack"),fields)
    revised = investigate(rows,("used",),fields)
    candidate = revised["candidate"]
    if not candidate or len(candidate)>2:
        raise ValueError("no in-budget proposal")
    pairs = [[i,j] for (i,a),(j,b) in combinations(enumerate(held),2)
             if a["observations"]==b["observations"] and label(a)!=label(b)]
    return dict(append_only=base["candidate"],candidate=candidate,
                baseline=evaluate(held,("used","ack")),changed=evaluate(held,candidate),
                at_export=dict(false_accept=sum(r["exported"] and not label(r) for r in held),
                               false_reject=sum(not r["exported"] and label(r) for r in held)),
                unresolved=pairs,release=False)


def study():
    tasks = conflicts(source())
    if len(tasks)!=1:
        raise ValueError("expected one matched challenge")
    size = tasks[0]["size"]
    controls = [("before_save","none"),("after_save","none"),("after_reply","none")]
    faults = [(cut,phase) for cut in ("after_save","after_reply")
              for phase in ("before_probe","after_probe")]
    with TemporaryDirectory() as home, ThreadingHTTPServer(("127.0.0.1",0),Handler) as server:
        thread = Thread(target=server.serve_forever,args=(0.02,))
        thread.start()
        try:
            def collect(group,cases):
                payload = (group.encode()*size)[:size]
                return [trial(server,Path(home)/(group+str(i)),cut,change,payload)
                        for i,(cut,change) in enumerate(cases)]
            fit = collect("development",controls)
            frozen = compare(fit,[])["candidate"]
            held = collect("challenge",controls+faults)
            result = compare(fit,held)
            if result["candidate"]!=frozen:
                raise ValueError("proposal changed")
            return dict(tasks=tasks,development=fit,challenge=held,result=result)
        finally:
            server.shutdown()
            thread.join()


if __name__=="__main__":
    if sys.argv[1:2]==["receiver"]:
        receiver(int(sys.argv[2]),sys.argv[3])
    else:
        print(json.dumps(study(),indent=2))
