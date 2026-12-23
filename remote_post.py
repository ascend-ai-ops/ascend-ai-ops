"""Fresh Ray order. The only posting authority lives on the receiving runner."""
from contextlib import closing
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from alarm_review import require,same
from closed_book import files,store
from cut_review import boot,fingerprint,reconstruct
from fork_journal import attach,backup,head,read
from journal_rewind import raw_state,refuse
from meter_service import canonical
from meter_volume import open_existing
from receipt_authority import current,freeze,initialize,post,projection,sync,transfer

CASES = ("before","lost","acked")
STEPS = ("request","window","alive","hold","take","creditable","reverse","settled","report")
CLIENT = STEPS[::2]
HERE = str(Path(__file__).resolve())


def put(path,value):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(canonical(value))
    tmp.rename(path)


def get(name):
    return json.loads(Path(name+".json").read_bytes())


def wait(name):
    until = time.monotonic()+180
    while not Path(name+".json").exists():
        if time.monotonic()>until:
            raise TimeoutError("no "+name)
        time.sleep(.1)
    return get(name)


def source():
    order = get("order")
    bill,_ = reconstruct(order,os.environ["GITHUB_SHA"],os.environ["GITHUB_RUN_ID"]+"-"+os.environ["GITHUB_RUN_ATTEMPT"])
    return fingerprint(order),[r[2] for r in bill["history"][:6]]


def owners(seed,case):
    return [fingerprint([seed,case,role])[:32] for role in ("book","old","new")]


def send(step,seed,host,parent,body):
    doc = dict(step=step,source=seed,host=host,previous=fingerprint(parent),body=body)
    put(step+".json",doc)
    return doc


def receive(step,seed,parent,other=None):
    msg = wait(step)
    require(msg["step"]==step and msg["source"]==seed and msg["previous"]==fingerprint(parent)
            and (not other or msg["host"]==other),"wrong mailbox or stale delivery")
    return msg


def first_four(path,book,writer,events):
    initialize(path,book,writer,events)
    state = current(path,book)[0]
    for m in events[:4]:
        state = post(path,state,state["head"],m)["state"]
    return state


def approval(held,writer,exited):
    return dict(scope=fingerprint([held,writer]),reconciled=held["head"],operations=True,
                billing=True,exit_observed=exited)


def crash():
    # Simulate process failure after INSERT but before committing the fifth row.
    seed,events = source()
    book,_,_ = owners(seed,"before")
    path = Path("before.db")
    state = current(path,book)[0]
    post(path,state,state["head"],events[4],before_commit=lambda:os._exit(41))


def handle(case,step,request,seed,events,client):
    path = Path(case+".db")
    book,a,b = owners(seed,case)
    if step=="window":
        state = first_four(path,book,a,events)
        require(same(request,dict(grant=state,message=events[4])),"unexpected fifth request")
        ack = None
        if case=="before":
            child = subprocess.run([sys.executable,"-B",HERE,"crash"],timeout=15)
            require(child.returncode==41,"missed transaction interruption")
        else:
            result = post(path,state,state["head"],events[4])
            if case=="acked":
                ack = result
        state,rows = current(path,book)
        held = freeze(path,state)
        return dict(ack=ack,held=held,exit_code=41 if case=="before" else None)
    state,rows = current(path,book)
    if step=="hold":
        require(request["running"] is True and request["writer"]==a,"no live writer")
        denial = refuse(transfer,path,state,b,approval(state,b,False))
        return dict(denial=denial,held=state)
    if step=="creditable":
        old = get("alive")["body"][case]
        require(same(request["exit"],dict(pid=old["pid"],code=42)) and request["writer"]==b
                and same(request["anchor"],head(rows[:4])) and same(request["message"],events[4]),
                "missing process exit or wrong restart request")
        grant = transfer(path,state,b,request["approval"])
        duplicate_grant = refuse(transfer,path,state,b,request["approval"])
        correction = post(path,grant,request["anchor"],request["message"])
        return dict(grant=grant,correction=correction,duplicate_grant=duplicate_grant)
    require(step=="settled" and same(request["grant"],state) and same(request["message"],events[5])
            and same(request["delayed"],get("request")["body"][case]),"changed reversal")
    old = request["delayed"]
    denial = refuse(post,path,old["grant"],old["grant"]["head"],old["message"])
    expired = dict(state,writer=a,epoch=1)
    old_credit = refuse(post,path,expired,state["head"],request["message"])
    reversal = post(path,state,state["head"],request["message"])
    last = reversal["state"]
    duplicate = post(path,last,last["head"],request["message"])
    return dict(late=denial,former_credit=old_credit,reversal=reversal,duplicate=duplicate,
                rows=current(path,book)[1])


def recipient(step,host):
    seed,events = source()
    i = STEPS.index(step)
    parent = seed if i==1 else get(STEPS[i-2])
    other = None if i==1 else get("request")["host"]
    msg = receive(STEPS[i-1],seed,parent,other)
    require(msg["host"]!=host,"same host")
    result = {c:handle(c,step,msg["body"][c],seed,events,msg["host"]) for c in CASES}
    send(step,seed,host,msg,result)


def status(root,book):
    state,rows = current(root/"copy.db",book)
    local = raw_state(store(root),book)
    require(state["phase"]=="mirror" and local["history"]==head(rows)
            and same(local["generation"],[[state["epoch"],state["writer"]]])
            and same(local["witness"],local["sender"]) and
            same(local["sender"],[[book,state["epoch"],state["writer"],*head(rows)]]),
            "inconsistent projection")
    return dict(local=local,copy=state)


def install(root,doc,events):
    # Four disposable files. Never permit the sender's backup to act as a recipient.
    grant = doc["state"]
    book = grant["book"]
    ref = store(root)
    with closing(open_existing(ref.journal)) as db,db:
        attach(db,ref)
        db.execute("ATTACH DATABASE ? AS cache",((root/"copy.db").resolve().as_uri()+"?mode=rw",))
        db.execute("BEGIN IMMEDIATE")
        rows = read(db,book)
        require(db.execute("SELECT book FROM projection_only").fetchall()==[(book,)]
                and db.execute("SELECT book FROM cache.identity").fetchall()==[(book,)]
                and db.execute("SELECT phase FROM cache.recipient_only").fetchall()==[("mirror",)]
                and grant["plan"]==fingerprint(events) and grant["phase"]=="active",
                "invalid mirror")
        old = db.execute("SELECT epoch,writer FROM main.grant_state").fetchone()
        require(old[0]<grant["epoch"] or old==(grant["epoch"],grant["writer"]),"older generation")
        for row in doc["tail"]:
            require(same(row[2],events[len(rows)]) and row[3]=="inserted","unplanned delta")
            rows.append(row)
            for table in ("main.records","cache.records"):
                db.execute("INSERT INTO "+table+" VALUES(?,?)",(len(rows),canonical(row)))
        require(same(head(rows),grant["head"]),"incomplete answer")
        for table in ("main.grant_state","cache.grant_state"):
            db.execute("UPDATE "+table+" SET epoch=?,writer=?",(grant["epoch"],grant["writer"]))
        for table in ("proof.confirmed","origin.ack"):
            db.execute("UPDATE "+table+" SET epoch=?,writer=?,n=?,digest=? WHERE book=?",
                       (grant["epoch"],grant["writer"],*head(rows),book))
    return status(root,book)


def start_copy(case,seed,events):
    book,a,_ = owners(seed,case)
    root = Path(case)
    root.mkdir()
    (root/"prior").mkdir()
    projection(store(root),book)
    path = root/"copy.db"
    initialize(path,book,a,events)
    with closing(open_existing(path)) as db,db:
        db.execute("UPDATE recipient_only SET phase='mirror'")
    rows = [[1,a,m,"inserted"] for m in events[:4]]
    grant = dict(book=book,writer=a,epoch=1,phase="active",plan=fingerprint(events),head=head(rows))
    install(root,dict(state=grant,tail=rows),events)
    for f in (*files(store(root)),path):
        backup(f,root/"prior"/f.name)
    return dict(grant=grant,message=events[4])


def writer():
    seed,events = source()
    put("outgoing.json",{c:start_copy(c,seed,events) for c in CASES})
    wait("stop")
    sys.exit(42)


def client(host):
    seed,events = source()
    child = subprocess.Popen([sys.executable,"-B",HERE,"writer"])
    try:
        pending = wait("outgoing")
        req = send("request",seed,host,seed,pending)
        window = receive("window",seed,req)
        peer = window["host"]
        require(peer!=host and child.poll() is None,"writer already gone")
        alive = {}
        for c in CASES:
            book,a,_ = owners(seed,c)
            ack = window["body"][c]["ack"]
            if ack:
                install(Path(c),ack,events)
            alive[c] = dict(writer=a,pid=child.pid,running=child.poll() is None,
                            seen=status(Path(c),book))
        sent = send("alive",seed,host,window,alive)
        hold = receive("hold",seed,sent,peer)
        require(child.poll() is None and all(hold["body"][c]["denial"]=="incomplete approval"
                for c in CASES),"promotion permitted during overlap")
        put("stop.json",True)
        code = child.wait(timeout=10)
        require(code==42,"no exit")
        take = {}
        for c in CASES:
            root = Path(c)
            book,_,b = owners(seed,c)
            for f in (*files(store(root)),root/"copy.db"):
                backup(root/"prior"/f.name,f)
            stale = status(root,book)
            grant = pending[c]["grant"]
            offline = refuse(sync,store(root),root/"copy.db",grant,events[4])
            require(same(stale,status(root,book)),"offline posting")
            held = hold["body"][c]["held"]
            take[c] = dict(writer=b,anchor=stale["local"]["history"],restored=stale,
                           exit=dict(pid=child.pid,code=code),offline=offline,message=events[4],
                           approval=approval(held,b,True))
        sent = send("take",seed,host,hold,take)
        response = receive("creditable",seed,sent,peer)
        reverse = {}
        for c in CASES:
            correction = response["body"][c]["correction"]
            installed = install(Path(c),correction,events)
            reverse[c] = dict(grant=correction["state"],local=installed,
                              message=events[5],delayed=pending[c])
        sent = send("reverse",seed,host,response,reverse)
        done = receive("settled",seed,sent,peer)
        final = {}
        for c in CASES:
            final[c] = install(Path(c),done["body"][c]["reversal"],events)
        send("report",seed,host,done,final)
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()


if __name__=="__main__":
    step = sys.argv[1]
    if step=="crash":
        crash()
    elif step=="writer":
        writer()
    elif step=="client":
        client(boot())
    else:
        recipient(step,boot())
