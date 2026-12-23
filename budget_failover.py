"""Trusted lab supervisor. Workers share only the order DB and the external services."""
from contextlib import ExitStack
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic_ns

from durable_budget import install, transaction
from volume_trial import check


def receipt_trial(preview):
    """A cancelled grant is not an interrupted read. Never settle it under the missing-receipt test."""
    if preview and preview.get("armed") is True:
        return
    signals = []
    if preview:
        for point in (preview["first"],preview["last"]):
            mon = point["monitor"]
            signals.append(dict(seq=point["seq"],reason=point["decision"]["reason"],
                                route=point["decision"]["route"],elapsed=point["end"]-point["start"],
                                scraped=mon["scraped"],at=mon["at"],issued=mon["issued"],
                                rows=len(mon["rows"])))
    raise RuntimeError("receipt test requires a dispatched read "+json.dumps(signals))


class Driver:
    def __init__(self,path,lines,start,prefix):
        self.path = path
        self.run = lines[0]["run"]
        install(path,lines,start,prefix)
        self.proof = dict(operations=[],windows=[])
        self.step_count = 0

    def state(self):
        with transaction(self.path,self.run) as db:
            return db.status()

    def execute(self,op,item,cut="",race=False,blocked=False,**extra):
        params = dict(op=op,item=item,cut=cut,run=self.run,**extra)
        result = []
        with ExitStack() as stack:
            children = [stack.enter_context(subprocess.Popen(
                [sys.executable,"-B",str(Path(__file__).with_name("budget_worker.py"))],
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)) for _ in range(2 if race else 1)]
            for child in children:
                check(child.stdout.readline().strip()=="ready","worker startup")
            for child in children:
                child.stdin.write(json.dumps(params)+"\n")
                child.stdin.flush()
            for child in children:
                code = child.wait(timeout=115)
                note = child.stdout.read().strip()
                check(code in (0,-9,42),"unexpected worker exit")
                result.append([child.pid,code,note])
        expected = [42] if blocked else ([-9] if cut else [0])+([42] if race else [])
        check(sorted(r[1] for r in result)==sorted(expected),
              f"unexpected admission or replay op={op} window={item.get('n')} "
              f"expected={expected} observed={result!r}")
        snapshot = self.state()
        self.proof["operations"].append(dict(op=op,cut=cut,n=item.get("n",0),exits=result,
                                             at=monotonic_ns(),status=snapshot))

    def window(self,scope,line,epoch,allowed,stimulus):
        n = self.state()["count"]+1
        request = dict(n=n,event=line["event"],epoch=epoch,allowed=allowed)
        if n==1:
            self.execute("reserve",request,"during")
        self.execute("reserve",request,"after" if n==2 else "")
        with transaction(self.path,self.run) as db:
            item = db.pending[0]
        self.execute("dispatch",item,"after" if n in (3,7,8) else "",
                     race=True,scope=scope,stimulus=stimulus)
        if n==3:
            with transaction(self.path,self.run) as db:
                receipt_trial(db.pending[2] if db.pending else None)
            self.execute("settle",item,blocked=True,withhold=True)
            self.execute("dispatch",item,blocked=True,scope=scope,stimulus=stimulus)
        if n==4:
            self.execute("settle",item,"during")
        self.execute("settle",item,"after" if n==5 else "")
        if n==5:
            self.execute("settle",item,blocked=True)
        with transaction(self.path,self.run) as db:
            self.step_count = db.c.step_count
            self.proof["windows"].append(db.entries[-1])
            return db.events[-1],db.c.history[-1]["action"]

    def retry(self,challenge):
        item = dict(challenge=challenge)
        self.execute("restore",item,"during")
        self.execute("restore",item,"after",race=True)
        self.execute("restore",item,blocked=True)
        with transaction(self.path,self.run) as db:
            owner,ident,action,proof = db.reload
            check(ident==challenge and proof is not None,"unknown recovery outcome")
            self.proof["recovery_owner"] = owner
            return dict(cap=db.c.cap,decisions=db.c.history,restore=json.loads(action)),json.loads(proof)
