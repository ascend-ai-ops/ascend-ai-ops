"""Restartable, single-host checkpoint coordinator for the isolated lab."""
from contextlib import closing
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys

from file_gate import Catalog, Grant, SCOPE
from meter_outbox import flush, history, request, settlement, setup
from observability.paths import decode
from path_replay import ARCHIVE, recorded


def exchange(**message):
    print(json.dumps(message),flush=True)
    return json.loads(sys.stdin.buffer.readline())


def pause(index,point):
    if exchange(index=index,point=point)!="go":
        raise RuntimeError("lost supervisor")
    return 1


def recover(c,address):
    # Lab supervisor has joined the sole previous controller/writer before restart.
    entries = c.db.execute("""SELECT a.name,a.lease,a.hold,l.owner,l.closed,h.drained
            FROM attempts a JOIN leases l ON a.lease=l.token
            JOIN holds h ON a.hold=h.token ORDER BY a.rowid""").fetchall()
    for i,(name,lease,hold,owner,closed,drained) in enumerate(entries):
        if closed is not None and drained:
            continue
        # Stop inside the credit transaction to exercise SQLite rollback.
        c.db.create_function("before_commit",0,lambda: pause(i,"credit-in-tx"))
        c.db.execute("""CREATE TEMP TRIGGER credit_stop AFTER INSERT ON main.outbox
            WHEN NEW.event LIKE 'credit-%' BEGIN SELECT before_commit(); END""")
        try:
            c.reconcile(name)
        finally:
            c.db.execute("DROP TRIGGER credit_stop")
        pause(i,"reconciled")
        if not drained:
            c.pool.confirm_drain(SCOPE[1],hold)
            pause(i,"drained")
        if closed is None:
            c.ledger.close(lease,owner)
    if entries:
        flush(c,address,lambda label:pause(len(entries)-1,label))


def next_grant(c,owner):
    # Restore the simulated operator approval only at the prescribed lab gate.
    if c.desk.snapshot(SCOPE)[2]=="manual":
        if exchange(review="manual")!="approved":
            raise PermissionError("manual hold")
        c.desk.change(SCOPE,"v1",mode="auto")
    epoch,enabled = c.db.execute("SELECT epoch,enabled FROM orders WHERE id=?",(SCOPE[1],)).fetchone()
    if enabled and c.db.execute("SELECT 1 FROM holds WHERE epoch=?",(epoch,)).fetchone():
        c.pool.change(SCOPE[1],epoch,False)
        epoch += 1
        enabled = False
    if not enabled:
        if exchange(review="storage")!="approved":
            raise PermissionError("storage hold")
        c.pool.change(SCOPE[1],epoch,True)
        epoch += 1
    lease = c.ledger.issue(owner,60_000_000_000)
    return Grant(owner,lease,c.pool.reserve(*SCOPE,epoch,1),epoch,1)


def control(root,run,address,owners):
    with closing(Catalog(root)) as c:
        if not c.files.exists():
            list(recorded())
            frame = json.loads(Path(__file__).with_name("examples").joinpath(ARCHIVE).read_bytes())
            c.init()
            setup(c,run)
            c.pool.publish(*decode(frame["events"][1]["rows"]))
        if c.db.execute("SELECT * FROM scope").fetchall()!=[(*SCOPE,run)]:
            raise ValueError("incorrect scope")
        while True:
            recover(c,address)
            i = c.db.execute("SELECT count(*) FROM attempts").fetchone()[0]
            if i==7:
                break
            g = next_grant(c,owners[i%2])
            reply = exchange(train=i,grant=asdict(g))
            payload = sys.stdin.buffer.read(reply["size"])
            name = c.stage(g,reply["step"],payload)
            pause(i,"staged")
            if i>=2:
                flush(c,address,lambda label:pause(i,label))
            c.materialize(g,name,payload,lambda label:pause(i,label))
            if i==3:
                c.pool.change(SCOPE[1],g.epoch,False)
            if i==4:
                c.desk.change(SCOPE,"v1",mode="manual")
            try:
                c.publish(g,name)
            except PermissionError:
                if i not in (3,4):
                    raise
                pause(i,"denied")
            else:
                if i in (3,4):
                    raise RuntimeError("stale authority published")
                pause(i,"indexed")
        records = history(c)
        inbox = request(address,"/snapshot/"+run)
        steps = []
        for name,_,owner,epoch,_,step,digest,state,_,_ in records:
            if state=="live":
                content = (c.files/name).read_bytes()
                if sha256(content).hexdigest()!=digest:
                    raise ValueError("unreadable committed object")
                steps.append([step,owner,epoch,digest])
        outbox = [[json.loads(body),sent] for body,sent in c.db.execute(
            "SELECT body,sent FROM outbox ORDER BY rowid")]
        result = dict(records=records,inbox=inbox,steps=steps,outbox=outbox,
                      retained=c.pool.used(),objects=sorted(p.name for p in c.files.iterdir()),
                      settled=settlement(run,records,inbox))
        print(json.dumps(dict(result=result)),flush=True)


if __name__=="__main__":
    control(**json.loads(sys.stdin.buffer.readline()))
