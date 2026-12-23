"""Isolate lock acquisition during eight synthetic billing slices. No Ray or live services."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic_ns,sleep
from unittest.mock import patch
from uuid import uuid4

from alarm_journal import AGE,create,operate,read
from alarm_review import require
from meter_batch import expected,install,stage,visible


def measure(mode,slot):
    with TemporaryDirectory() as tmp,ThreadPoolExecutor(1) as pool:
        db = Path(tmp)/"shared.db"
        run = uuid4().hex
        scope = ["blue","train-1",run]
        create(db,scope)
        install(db,run)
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
        with patch.dict(os.environ,METER_LAYOUT="sliced" if mode=="short" else ""):
            seen = monotonic_ns()
            event = operate(db,scope,"other_free",uuid4().hex,seen,"reserve")
            returned = monotonic_ns()
        chunks = job.result()
        require(visible(db)==expected(run) and read(db)["events"]==[event],"unexpected writes")
        age = event["at"]-seen
        require(event["outcome"]==("expired" if age>=AGE else "reserved"),"age check")
        return dict(mode=mode,slot=slot,overlap=chunks[slot]["start"]<=seen<chunks[slot]["ending"],
                    age_ns=age,response_ns=returned-seen,outcome=event["outcome"],
                    batch_ns=chunks[-1]["committed"]-chunks[0]["start"])


if __name__=="__main__":
    trials = [measure(mode,slot) for slot in (0,1) for mode in ("default","short","short","default")]
    print(json.dumps(trials,sort_keys=True))
    for mode in ("default","short"):
        rows = [t for t in trials if t["mode"]==mode and t["overlap"]]
        print(json.dumps(dict(mode=mode,overlap=len(rows),reserved=sum(t["outcome"]=="reserved" for t in rows),
                              age_ms=[round(t["age_ns"]/1e6,2) for t in rows],
                              batch_ms=[round(t["batch_ns"]/1e6,2) for t in rows])))
