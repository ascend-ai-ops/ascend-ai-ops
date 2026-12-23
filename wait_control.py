"""Counterbalance the same eight writes with no observer, default wait or short waits."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic_ns,sleep
from unittest.mock import patch
from uuid import uuid4

from alarm_journal import AGE,connect,create,operate,read
from alarm_review import require
from meter_batch import expected,install,stage,visible
from wait_review import split,waits

ORDERS = [("alone","default","short"),("short","alone","default"),("default","short","alone")]


def measure(mode,slot):
    with TemporaryDirectory() as tmp,ThreadPoolExecutor(1) as pool:
        db = Path(tmp)/"shared.db"
        run = uuid4().hex
        scope = ["blue","train-1",run]
        create(db,scope)
        install(db,run)
        with closing(connect(db)) as conn,conn:
            conn.execute("CREATE TABLE wait_clock(mode,nonce,op,at,attempt,locked,retries)")
        opened = Event()

        def write():
            chunks = []
            for i in range(8):
                chunks.append(stage(db,run,i,opened=opened if i==slot else None,delay=.0375))
                if i<7:
                    sleep(.005)
            return chunks

        job = pool.submit(write)
        require(opened.wait(3),"writer failed to start")
        if mode!="alone":
            with patch.dict(os.environ,METER_LAYOUT="sliced",METER_WAIT=mode):
                operate(db,scope,"other_free",uuid4().hex,monotonic_ns(),"reserve")
        chunks = job.result()
        with closing(connect(db)) as conn:
            trace = conn.execute("SELECT * FROM wait_clock").fetchall()
        return dict(mode=mode,slot=slot,scope=scope,chunks=chunks,rows=visible(db),
                    log=read(db),trace=trace)


def audit(data):
    from alarm_review import same
    runs = set()
    result = {m:[] for m in ORDERS[0]}
    plan = [(m,s) for s in (0,1) for order in ORDERS for m in order]
    require(len(data)==len(plan),"missing counterfactual")
    for row,(mode,slot) in zip(data,plan):
        run = row["scope"][2]
        log = row["log"]
        require(run not in runs and same([row["mode"],row["slot"]],[mode,slot]) and
                row["scope"]==log["scope"]==["blue","train-1",run] and same(row["rows"],expected(run)),
                "wrong input")
        runs.add(run)
        chunks = row["chunks"]
        for i,c in enumerate(chunks):
            require(c["index"]==i and c["ending"]-c["start"]>=37_500_000 and
                    c["ending"]<=c["committed"] and
                    (i==0 or c["start"]-chunks[i-1]["committed"]>=5_000_000),"changed work")
        parts = split(chunks,chunks[0]["start"])
        if mode=="alone":
            require(not log["entries"] and not log["events"] and not row["trace"],"control had traffic")
        else:
            obs, = waits(log["events"],row["trace"],mode)
            e, = log["events"]
            expired = obs["age_ns"]>=AGE
            require(e["phase"]=="other_free" and e["op"]=="reserve" and
                    e["outcome"]==("expired" if expired else "reserved") and
                    same(log["entries"],[] if expired else [["other_free",e["nonce"],"reserved",None]]),
                    "unverified reserve")
            parts.update(obs,overlap=chunks[slot]["start"]<=e["seen"]<chunks[slot]["ending"])
        result[mode].append(parts)
    return result


if __name__=="__main__":
    raw = [measure(m,s) for s in (0,1) for order in ORDERS for m in order]
    Path("results/control.json").write_text(json.dumps(raw,sort_keys=True))
    print(json.dumps(audit(raw),sort_keys=True))
