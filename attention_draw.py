"""Calibrate on the retained miss. Seal the forecast before drawing fresh arrivals."""
import json
import os
from pathlib import Path
import secrets
import sys
import time

from alarm_review import require
from attention_plan import RAY,SEED,commit,sequence
from attention_review import audit_stage
from cut_review import boot,fingerprint
from forecast_draw import topology
from forecast_evidence import load,replay
from proposal_replay import order
from quota_cadence_draw import execute


def source():
    d = load()
    report = replay(d)
    failed = [r for r in report["hosts"]["C"] if r["joint"] and not r["met"]]
    require(len(failed)==1 and failed[0]["arm"]=="protected" and failed[0]["late"]==42
            and d["later"]["C"]["draws"][failed[0]["draw"]]["seed"]==SEED,"wrong calibration")
    return fingerprint(d)


def draw(label,rev,key,held):
    data = dict(label=label,rev=rev,key=key,host=boot(),ray=RAY,topology=topology(),
                seed=secrets.randbits(52) if held else SEED,sampled_ns=time.monotonic_ns(),trials=[])
    for mode in sequence(label,held):
        t = execute(0,10000,data["seed"],"attention_trial.py",("-e","IMPLEMENTATION="+mode))
        data["trials"].append(t)
        print(label,held,mode,t["receipt"]["compile"],flush=True)
    return data


if __name__=="__main__":
    label,rev = os.environ["DRAW"],os.environ["GITHUB_SHA"]
    key = os.environ["GITHUB_RUN_ID"]+"-"+os.environ["GITHUB_RUN_ATTEMPT"]
    require(os.environ["RAY_REV"]==RAY,"wrong Ray revision")
    target = Path("before-"+label+".json")
    if sys.argv[1:]==["before"]:
        parent = source()
        early = draw(label,rev,key,False)
        group,_ = audit_stage(early,label,rev,key,False,order())
        ticket = dict(parent=parent,early=early,source=fingerprint(early),proposal=commit(group),
                      issued_ns=time.monotonic_ns(),release=False)
        target.write_text(json.dumps(ticket,separators=(",",":")))
        with open(os.environ["GITHUB_OUTPUT"],"a") as out:
            print("pin="+fingerprint(ticket),file=out)
    elif sys.argv[1:]==["future"]:
        ticket = json.loads(target.read_bytes())
        require(fingerprint(ticket)==os.environ["PIN"] and ticket["parent"]==source(),"precommit mismatch")
        future = draw(label,rev,key,True)
        future["sealed"] = fingerprint(ticket)
        Path("future-"+label+".json").write_text(json.dumps(future,separators=(",",":")))
    else:
        raise ValueError("unknown stage")
