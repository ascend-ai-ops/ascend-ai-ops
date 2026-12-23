"""Single-host takeover experiment. An exit code is never a billing receipt."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import sqlite3
import subprocess
import sys
from time import monotonic_ns as now,process_time_ns,sleep
from uuid import uuid4

from alarm_journal import connect
from meter_batch import expected,stage,visible
from meter_volume import Binding,Fenced


def identity(path):
    stat = Path(path).stat()
    return [stat.st_dev,stat.st_ino]


def configure(path):
    volume = uuid4().hex
    with closing(connect(path)) as db,db:
        db.executescript("""
            CREATE TABLE authority(id INTEGER PRIMARY KEY CHECK(id=1),volume TEXT,epoch INTEGER);
            CREATE TABLE stage_history(idx INTEGER PRIMARY KEY,epoch,pid,start,ending);
        """)
        db.execute("INSERT INTO authority VALUES (1,?,1)",(volume,))
    return Binding(str(path),volume,1)


def transfer(old,run,prior,file_id):
    """Compare the caller's last observed prefix and the actual persisted data under one lock."""
    path = old.path
    new = Binding(path,old.volume,old.epoch+1)
    with closing(connect(path)) as db,db:
        db.execute("BEGIN IMMEDIATE")
        old.guard(db)
        if identity(path)!=file_id or db.execute("PRAGMA quick_check").fetchall()!=[("ok",)]:
            raise Fenced("wrong file or failed check")
        history = db.execute("SELECT * FROM stage_history ORDER BY idx").fetchall()
        rows = db.execute("SELECT * FROM staging ORDER BY seq").fetchall()
        billed = db.execute("SELECT * FROM usage ORDER BY seq").fetchall()
        if (old.epoch!=1 or len(prior)!=4 or history!=[tuple(r) for r in prior]
            or rows!=expected(run)[:16] or billed or
            db.execute("SELECT * FROM contract").fetchall()!=[("red","batch-2",run,0)]):
            raise Fenced("unexpected partial batch")
        if db.execute("UPDATE authority SET epoch=? WHERE id=1 AND volume=? AND epoch=?",
                      (new.epoch,old.volume,old.epoch)).rowcount!=1:
            raise Fenced("another claimant")
    return new,dict(rows=len(rows),billed=len(billed),history=history,at=now())


def send(value):
    print(json.dumps(value),flush=True)


def resources():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(cpu=process_time_ns(),peak_kib=rss//1024 if sys.platform=="darwin" else rss)


def worker(path,run,external=False):
    if not external:
        send(dict(pid=os.getpid(),ready=now(),**resources()))
    for line in sys.stdin:
        vol,epoch,index = json.loads(line)
        class Marker:
            def set(self):
                if epoch==1 and index==4:
                    send(dict(in_transaction=now(),**resources()))
                    os._exit(41)
                if index==0:
                    send("open")
        result = stage(path,run,index,opened=Marker(),delay=.0375,binding=Binding(str(path),vol,epoch))
        if index==7:
            os._exit(42)  # Commit succeeded. Only a readback can tell the supervisor.
        if index==6 and external:
            result["usage_sample"] = dict(current=int(Path("/sys/fs/cgroup/memory.current").read_text()),
                                          at=now(),**resources())
        send(result)


def serve_socket(path,run):
    import socket
    started = now()
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as listener:
        listener.bind(str(path.with_name("spare.sock")))
        listener.listen(1)
        ready = now()
        listener.settimeout(240)
        client,_ = listener.accept()
        with client:
            sys.stdin,sys.stdout = client.makefile("r"),client.makefile("w")
            send(dict(pid=os.getpid(),ready=ready,started=started,run=run,connected=now(),
                      cap=int(Path("/sys/fs/cgroup/memory.max").read_text()),**resources()))
            worker(path,run,external=True)


class Standby:
    def __init__(self,path,run):
        import socket
        self.sock = socket.socket(socket.AF_UNIX,socket.SOCK_STREAM)
        self.sock.settimeout(8)
        self.sock.connect(str(path.with_name("spare.sock")))
        self.incoming,self.outgoing = self.sock.makefile("r"),self.sock.makefile("w")
        self.info = self.read()
        if self.info["run"]!=run:
            raise RuntimeError("wrong standby")

    def read(self):
        return json.loads(self.incoming.readline())

    def post(self,binding,index):
        self.outgoing.write(json.dumps([binding.volume,binding.epoch,index])+"\n")
        self.outgoing.flush()

    def exited(self,code):
        # Only the host can verify the other container's exit code.
        if code!=42 or self.incoming.read():
            raise RuntimeError("unexpected completion")
        self.info.update(observed=now())

    def close(self):
        self.incoming.close()
        self.outgoing.close()
        self.sock.close()


class Writer:
    def __init__(self,path,run):
        started = now()
        self.proc = subprocess.Popen([sys.executable,"-B",str(Path(__file__).resolve()),str(path),run],
                                     stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
        self.info = dict(self.read(),started=started)
        if self.info["pid"]!=self.proc.pid:
            raise RuntimeError("wrong process")

    def read(self):
        return json.loads(self.proc.stdout.readline())

    def post(self,binding,index):
        self.proc.stdin.write(json.dumps([binding.volume,binding.epoch,index])+"\n")
        self.proc.stdin.flush()

    def exited(self,code):
        self.proc.stdin.close()
        status = self.proc.wait(timeout=4)
        if status!=code or self.proc.stdout.read():
            raise RuntimeError("unexpected exit or acknowledgement")
        self.proc.stdout.close()
        self.info.update(exit=status,observed=now())

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            self.proc.wait(timeout=4)
        self.proc.stdin.close()
        self.proc.stdout.close()


def load_volume(path):
    """A fixed, bounded stream of real buffered writes followed by fsync."""
    marks = []
    digest = sha256()
    start = now()
    with open(path,"xb") as stream:
        for index in range(64):
            block = bytes([index])*262144
            before = now()
            stream.write(block)
            stream.flush()
            os.fsync(stream.fileno())
            marks.append([before,now()])
            digest.update(block)
            sleep(.008)
    return dict(file=identity(path),start=start,marks=marks,end=now(),size=path.stat().st_size,
                digest=digest.hexdigest())


def snapshot(path):
    path = Path(path)
    with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True)) as db:
        db.execute("BEGIN")
        db.execute("PRAGMA query_only=ON")
        return dict(file=identity(path),authority=db.execute("SELECT * FROM authority").fetchall(),
                    rows=db.execute("SELECT * FROM usage ORDER BY seq").fetchall(),
                    history=db.execute("SELECT * FROM stage_history ORDER BY idx").fetchall(),
                    scope=json.loads(db.execute("SELECT scope FROM binding").fetchone()[0]),
                    entries=[list(row[:3])+[json.loads(row[3]) if row[3] else None] for row in
                             db.execute("SELECT phase,nonce,state,receipt FROM requests ORDER BY rowid")])


class Recovery:
    def __init__(self,path,run,mode):
        if mode not in ("cold","warm") or not run.endswith("-"+mode+"-sliced"):
            raise ValueError("wrong schedule")
        self.path,self.run,self.mode = Path(path),run,mode
        self.file = identity(path)
        self.first = configure(path)
        self.active = Writer(path,run)
        self.next = None
        if mode=="warm":
            self.next = Standby(self.path,run) if os.environ.get("METER_ISOLATED")=="1" else Writer(path,run)

    def execute(self,ready,reply):
        try:
            with ThreadPoolExecutor(1) as io:
                writes = io.submit(load_volume,self.path.with_name("load.bin"))
                record = self.takeover(ready,reply)
                record["handoff"]["io"] = writes.result(timeout=10)
                return record
        finally:
            self.active.close()
            if self.next:
                self.next.close()

    def takeover(self,ready,reply):
        chunks = []
        first = self.active
        for i in range(4):
            first.post(self.first,i)
            if i==0:
                if first.read()!="open":
                    raise RuntimeError("no pressure")
                ready.set()
            row = first.read()
            row["visible"] = len(visible(self.path))
            chunks.append(row)
            if i==0:
                resumed = reply.wait(.150)
                until = now()
            else:
                sleep(.005)
        first.post(self.first,4)
        first.info.update(first.read())
        first.exited(41)
        if not self.next:
            self.next = Writer(self.path,self.run)
        other = self.next
        prior = [[i,1,first.proc.pid,c["start"],c["ending"]] for i,c in enumerate(chunks)]
        binding,anchor = transfer(self.first,self.run,prior,self.file)
        try:
            stage(self.path,self.run,4,binding=self.first)
        except Fenced:
            rejected = now()
        else:
            raise RuntimeError("old writer still active")
        for i in range(4,7):
            other.post(binding,i)
            row = other.read()
            row["visible"] = len(visible(self.path))
            chunks.append(row)
            sleep(.005)
        other.post(binding,7)
        other.exited(42)
        seal = snapshot(self.path)
        if seal["rows"]!=[tuple(t) for t in expected(self.run)] or len(seal["history"])!=8:
            raise RuntimeError("unconfirmed batch")
        confirmed = now()
        _,_,_,start,end = seal["history"][-1]
        chunks.append(dict(index=7,start=start,ending=end,committed=confirmed,visible=32))
        # Replaying the same logical request must leave the publication unchanged.
        replay = stage(self.path,self.run,7,binding=binding)
        handoff = dict(mode=self.mode,first=first.info,second=other.info,anchor=anchor,
                       rejected=rejected,confirmed=confirmed,history=seal["history"],
                       authority=seal["authority"],volume=self.first.volume)
        return dict(start=chunks[0]["start"],ending=end,committed=confirmed,chunks=chunks,
                    resumed=resumed,until=until,replay=int(replay is not None),handoff=handoff)


if __name__=="__main__":
    if sys.argv[1]=="listen":
        serve_socket(Path("/meter/alarms.db"),sys.argv[2])
    elif sys.argv[1:]==["verify"]:
        path = Path("/meter/alarms.db")
        image = snapshot(path)
        image.update(load_digest=sha256(path.with_name("load.bin").read_bytes()).hexdigest(),
                     read_only=bool(os.statvfs(path).f_flag & os.ST_RDONLY),at=now())
        send(image)
    else:
        worker(*sys.argv[1:])
