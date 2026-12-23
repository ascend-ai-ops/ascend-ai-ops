"""Single-host rollout journal and replaceable decision process for the CPU exercise."""
from contextlib import closing
import json
import os
from pathlib import Path
import select
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic_ns as clock,sleep

from engine_path import after_probe
from slot_protocol import sha


def create(path,scope):
    Path(path).touch(exist_ok=False)
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript("""
          CREATE TABLE controller(scope TEXT PRIMARY KEY,epoch INTEGER);
          CREATE TABLE receipts(phase INTEGER PRIMARY KEY, event TEXT UNIQUE, data TEXT);
        """)
        db.execute("INSERT INTO controller VALUES (?,0)",(scope,))


def decision(path,scope,phase,checksum,fault="none"):
    if type(phase)!=int or phase not in (0,1) or fault not in ("none","before","after"):
        raise ValueError("bad command")
    event = sha([scope,phase,checksum])
    with closing(sqlite3.connect(path)) as db,db:
        db.execute("PRAGMA synchronous=FULL")
        db.execute("BEGIN IMMEDIATE")
        owner,current = db.execute("SELECT scope,epoch FROM controller").fetchone()
        if owner!=scope:
            raise ValueError("different trial")
        prior = db.execute("SELECT event,data FROM receipts WHERE phase=?",(phase,)).fetchone()
        if prior:
            receipt = json.loads(prior[1])
            if prior[0]!=event or current!=receipt["next"]:
                raise ValueError("stale or conflicting transition")
            return dict(action="read",pid=os.getpid(),receipt=receipt)
        if current!=phase:
            raise ValueError("invalid prior epoch")
        target = after_probe(phase,checksum)
        if target==phase:
            raise ValueError("probe did not authorize a change")
        receipt = dict(event=event,phase=phase,next=target,writer=os.getpid(),written=clock())
        db.execute("INSERT INTO receipts VALUES (?,?,?)",(phase,event,json.dumps(receipt)))
        db.execute("UPDATE controller SET epoch=? WHERE epoch=?",(target,phase))
        if fault=="before":
            os._exit(71)
        db.commit()
        if fault=="after":
            os._exit(72)
        return dict(action="write",pid=os.getpid(),receipt=receipt)


def worker(path):
    print(os.getpid(),flush=True)
    for msg in sys.stdin:
        args = json.loads(msg)
        delay = args.pop("delay_ms",0)
        if not 0<=delay<=200:
            raise ValueError("outside lab delay")
        if delay:
            sleep(delay/1000)
        answer = decision(path,**args)
        print(json.dumps(answer),flush=True)


def read_line(child):
    ready,_,_ = select.select([child.stdout],[],[],8)
    if not ready:
        raise TimeoutError("controller unresponsive")
    return child.stdout.readline()


class Authority:
    def __init__(self,scope,fault,delay_ms=0):
        self.delay_ms = delay_ms
        self.scope,self.fault = scope,fault
        self.children = []
        self.events = []

    def __enter__(self):
        self.storage = TemporaryDirectory()
        self.path = str(Path(self.storage.name)/"controller.sqlite")
        begin = clock()
        try:
            create(self.path,self.scope)
            for _ in range(2):
                child = subprocess.Popen([sys.executable,"-B","-S",__file__,self.path],
                                         stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
                self.children.append(child)
                if int(read_line(child))!=child.pid:
                    raise ValueError("controller readiness")
            self.setup = [begin,clock()]
            return self
        except BaseException:
            self.__exit__(None,None,None)
            raise

    def __exit__(self,*exc):
        for child in self.children:
            child.stdin.close()
            if child.poll() is None:
                try:
                    child.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            child.stdout.close()
        self.storage.cleanup()

    def decide(self,phase,checksum):
        args = dict(scope=self.scope,phase=phase,checksum=checksum,delay_ms=self.delay_ms if phase==0 else 0,
                    fault=self.fault if phase==1 else "none")
        begin = clock()
        result = dict(begin=begin)
        for index,child in enumerate(self.children):
            child.stdin.write(json.dumps(args)+"\n")
            child.stdin.flush()
            line = read_line(child)
            if line:
                result.update(json.loads(line),end=clock())
                self.events.append(result)
                return result["receipt"]["next"]
            code = child.wait(timeout=3)
            if index or phase!=1 or code not in (71,72):
                raise RuntimeError("unplanned controller failure")
            result.update(failed=clock(),exit=code)
            args["fault"] = "none"
        raise RuntimeError("no controller")

    def snapshot(self):
        with closing(sqlite3.connect(self.path)) as db:
            scope,epoch = db.execute("SELECT scope,epoch FROM controller").fetchone()
            receipts = [json.loads(r[0]) for r in db.execute("SELECT data FROM receipts ORDER BY phase")]
        return dict(scope=scope,epoch=epoch,receipts=receipts,events=self.events,
                    setup=self.setup,pids=[p.pid for p in self.children])


if __name__=="__main__":
    worker(sys.argv[1])
