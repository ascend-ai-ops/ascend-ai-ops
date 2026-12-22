"""Run separate local processes against temporary copies of the simulated invoice."""
from contextlib import closing
import json
from multiprocessing import get_context
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from dispute import decide,initialize,snapshot,submit


def crash(path,scope):
    with closing(sqlite3.connect(path)) as db:
        db.execute("BEGIN IMMEDIATE")
        if decide(db,scope,"executor","apply",2)=="accepted":
            os._exit(73)


def worker(path,scope,gate,actor,action):
    gate.wait(timeout=20)
    submit(path,scope,actor,action,2)


def join(process):
    process.join(25)
    if process.is_alive():
        process.terminate()
        process.join()
        raise TimeoutError("local actor")
    return process.exitcode


def trial(folder,mode):
    path=folder/(mode+".db")
    scope=initialize(path)
    ctx=get_context("spawn")
    for actor,action,version in [
            ("executor","approve",1),("reviewer","approve",1),("reviewer","apply",1),
            ("reviewer","revoke",1),("executor","apply",1),("reviewer","approve",2),
            ("executor","apply",1)]:
        submit(path,scope,actor,action,version)
    before=snapshot(path)
    proc=ctx.Process(target=crash,args=(path,scope))
    proc.start()
    code=join(proc)
    after=snapshot(path)
    if code!=73 or before!=after:
        raise ValueError("partial commit")
    if mode=="revoked":
        submit(path,scope,"reviewer","revoke",2)
    gate=ctx.Barrier(5)
    tasks=[("executor","apply")]*4
    tasks.append(("reviewer","revoke") if mode=="race" else ("executor","apply"))
    workers=[ctx.Process(target=worker,args=(path,scope,gate,*args)) for args in tasks]
    for child in workers:
        child.start()
    codes=[join(child) for child in workers]
    if any(codes):
        raise ValueError("actor failure")
    submit(path,scope,"reviewer","revoke",2)
    submit(path,scope,"executor","apply",2)
    return dict(crash=code,after_crash=after,workers=codes,final=snapshot(path))


def run():
    with TemporaryDirectory() as folder:
        return {mode:trial(Path(folder),mode) for mode in ("revoked","applied","race")}


if __name__=="__main__":
    Path("dispute.json").write_text(json.dumps(run()))
