"""Exercise the public file catalog across real publisher process boundaries."""
from contextlib import closing
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys

from file_gate import Catalog, Grant, SCOPE
from lease_bill import Line
from publication_bill import reconcile
from observability.paths import decode
from path_replay import recorded, ARCHIVE, DIGEST

CASES = ("seed","storage-written","manual-synced","renew-synced",
         "kill-synced","kill-indexed","resume")


def publisher():
    header = json.loads(sys.stdin.buffer.readline())
    data = sys.stdin.buffer.read(header["size"])
    grant = Grant(**header["grant"])
    name = header["name"]

    def stop(label):
        print(label,flush=True)
        if sys.stdin.buffer.readline() != b"go\n":
            raise RuntimeError("no controller")

    with closing(Catalog(header["root"])) as catalog:
        try:
            catalog.materialize(grant,name,data,stop)
            result = catalog.publish(grant,name)
            stop("indexed")
            print(result,catalog.publish(grant,name),flush=True)
        except PermissionError:
            print("denied",flush=True)


def visible(root):
    # Separate connection and a fresh open, never the writer's cached payload.
    with closing(sqlite3.connect(Path(root)/"control.db")) as db:
        out = []
        for step,name in db.execute("SELECT step,name FROM attempts WHERE status='live' ORDER BY step"):
            payload = (Path(root)/"objects"/name).read_bytes()
            out.append([step,sha256(payload).hexdigest(),len(payload),name])
        return out


def drive(catalog,case,grant,name,data):
    root = catalog.root
    header = dict(root=str(root),name=name,grant=asdict(grant),size=len(data))
    events = []
    counterexample = None
    # Separate throwaway namespace models a write-once permission check.
    baseline = root/"unchecked.tmp"
    if case in ("storage-written","manual-synced","renew-synced"):
        with catalog.pool.transaction():
            catalog.check(grant)
        baseline.write_bytes(data)
    with subprocess.Popen([sys.executable,"-B",__file__,"write"],
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE) as child:
        try:
            child.stdin.write(json.dumps(header).encode()+b"\n"+data)
            child.stdin.flush()
            while True:
                label = child.stdout.readline().decode().strip()
                if not label:
                    raise RuntimeError("publisher vanished")
                events.append([label,visible(root)])
                if label in ("published duplicate","denied"):
                    break
                if case == "kill-"+label:
                    child.kill()
                    break
                if ((case=="storage-written" and label=="written")
                        or (case in ("manual-synced","renew-synced") and label=="synced")):
                    if case=="manual-synced":
                        catalog.desk.change(SCOPE,"v1",mode="manual")
                    else:
                        catalog.pool.change(SCOPE[1],grant.epoch,False)
                        if case=="renew-synced":
                            catalog.pool.change(SCOPE[1],grant.epoch+1,True)
                    baseline.replace(root/"unchecked")
                    counterexample = sha256((root/"unchecked").read_bytes()).hexdigest()
                    (root/"unchecked").unlink()
                child.stdin.write(b"go\n")
                child.stdin.flush()
            code = child.wait(timeout=15)
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
    if code != (-signal.SIGKILL if case.startswith("kill-") else 0):
        raise RuntimeError("wrong publisher exit")
    return dict(events=events,exit=code,unchecked=counterexample)


def exercise(root,run,commit,owners,produce):
    list(recorded())
    frame = json.loads(Path(__file__).with_name("examples").joinpath(ARCHIVE).read_bytes())["events"][1]
    version,items = decode(frame["rows"])
    rows,meter = [],[]
    with closing(Catalog(root)) as cat:
        cat.init()
        cat.pool.publish(version,items)
        for i,case in enumerate(CASES):
            owner = owners[i%2]
            if i==1:
                # A storage-only renewal must not advance the compute authority.
                cat.pool.change(SCOPE[1],3,False)
                cat.pool.change(SCOPE[1],4,True)
            epoch = 2*i+1 if i==0 else 2*i+3
            grant = Grant(owner,cat.ledger.issue(owner,60_000_000_000),
                          cat.pool.reserve(*SCOPE,epoch,version),epoch,version)
            step,data,source = produce(i%2,grant)
            name = cat.stage(grant,step,data)
            event = f"attempt-{i}"
            worker_epoch = cat.db.execute("SELECT epoch FROM leases WHERE token=?",
                                          (grant.lease,)).fetchone()[0]
            def charge(line):
                return dict(name=name,epoch=worker_epoch,storage=grant.epoch,line=asdict(line))
            meter.append(charge(Line(event,*SCOPE,run,step,owner,1)))
            trace = drive(cat,case,grant,name,data)
            current = cat.desk.snapshot(SCOPE)
            auth = cat.db.execute("SELECT enabled,epoch FROM orders WHERE id=?",(SCOPE[1],)).fetchone()
            state = cat.db.execute("SELECT status FROM attempts WHERE name=?",(name,)).fetchone()[0]
            size = (cat.files/name).stat().st_size
            # Refuse release before a pending publisher's partial file is accounted for.
            if state!="live":
                try:
                    cat.pool.confirm_drain(SCOPE[1],grant.hold)
                except sqlite3.IntegrityError:
                    trace["early_drain"] = "blocked"
                else:
                    raise RuntimeError("premature release")
            action = cat.reconcile(name)
            if cat.reconcile(name) != action:
                raise RuntimeError("non-idempotent reconciliation")
            if action=="removed":
                meter.append(charge(Line(f"reverse-{i}",*SCOPE,run,step,owner,-1,event)))
            cat.pool.confirm_drain(SCOPE[1],grant.hold)
            cat.ledger.close(grant.lease,owner)
            objects = sorted([sha256(p.read_bytes()).hexdigest(),p.stat().st_size,p.name]
                             for p in cat.files.iterdir())
            rows.append(dict(case=case,name=name,owner=owner,epoch=epoch,step=step,source=source,
                             digest=sha256(data).hexdigest(),size=size,compute=current[2:4],
                             storage=auth,before=state,action=action,objects=objects,
                             visible=visible(root),retained=cat.pool.used(),**trace))
            if current[2]=="auto":
                cat.desk.change(SCOPE,"v1",mode="manual")
            cat.desk.change(SCOPE,"v1",mode="auto")
            if auth==(1,epoch):
                cat.pool.change(SCOPE[1],epoch,False)
            if auth!=(1,epoch+2):
                cat.pool.change(SCOPE[1],epoch+1,True)
        steps = cat.db.execute("""SELECT step,owner,epoch,digest FROM attempts JOIN leases
                ON lease=token WHERE status='live' ORDER BY step""").fetchall()
        leases = cat.db.execute("SELECT owner,epoch,closed FROM leases ORDER BY rowid").fetchall()
        holds = cat.db.execute("SELECT id,epoch,version,drained FROM holds ORDER BY rowid").fetchall()
        attempts = cat.db.execute("""SELECT a.name,l.owner,l.epoch,h.epoch,a.step,a.digest,a.status
                FROM attempts a JOIN leases l ON l.token=a.lease JOIN holds h ON h.token=a.hold
                WHERE l.closed='released' AND h.drained=1 ORDER BY a.rowid""").fetchall()
    return dict(schema=2,commit=commit,run=run,archive=DIGEST,rows=rows,steps=steps,leases=leases,
                holds=holds,attempts=attempts,meter=meter,
                settled=reconcile(run,steps,leases,attempts,meter),
                release=False)


if __name__ == "__main__" and sys.argv[1:]==["write"]:
    publisher()
