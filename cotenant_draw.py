"""Concurrent per-pool CPU trials with paired tenant clocks."""
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic_ns

from alarm_review import require
from attention_draw import source
from attention_evidence import PIN,load,replay
from attention_plan import RAY,SEED,sequence
from command_job import docker
from cotenant_plan import layout,partition,plan
from cotenant_review import audit
from cut_review import boot,fingerprint
from forecast_draw import topology
from proposal_replay import order
from quota_cadence_draw import execute


def cpus(mask):
    return "--cpuset-cpus="+",".join(map(str,mask))


def paired(pool,mode,masks,seed,pair):
    name = "prior-training"
    with TemporaryDirectory() as tmp:
        common = ("--volume",tmp+":/sync","-e","PAIR="+pair)
        begin = monotonic_ns()
        try:
            docker("run","-d","--name",name,"--network","none","--memory=4g","--memory-swap=4g",
                   "--cpu-period=10000","--cpu-quota=10000",cpus(masks["shared"]),"-e","GITHUB_SHA",
                   *common,"query","python","-B","cotenant_trial.py","resident")
            t = execute(0,10000,seed,"cotenant_trial.py",
                        (*common,cpus(masks[pool]),"-e","IMPLEMENTATION="+mode))
            status = subprocess.check_output(["docker","wait",name],timeout=30,text=True).strip()
            require(status=="0" and (Path(tmp)/"guest").read_text()==pair,"pair did not complete")
            t.update(resident=json.loads((Path(tmp)/"resident.json").read_bytes()),pair=pair,
                     opened=begin,closed=monotonic_ns())
            return t
        except Exception:
            docker("logs",name)
            raise
        finally:
            docker("rm","-f",name)


def draw(label,rev,key,held):
    seed = secrets.randbits(52) if held else SEED
    masks = partition(sorted(os.sched_getaffinity(0)))
    device = topology()
    device["siblings"] = {str(cpu):(Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
                                   .read_text().strip()) for ids in masks.values() for cpu in ids}
    data = dict(seed=seed,sampled_ns=monotonic_ns(),label=label,host=boot(),topology=device,rev=rev,
                ray=RAY,key=key,masks=masks,pools={})
    for pool in layout(label,held):
        trials = []
        for mode in sequence(label,held):
            pair = fingerprint([key,label,seed,pool,mode])
            trials.append(paired(pool,mode,masks,seed,pair))
            print(label,held,pool,mode,flush=True)
        data["pools"][pool] = trials
    return data


if __name__=="__main__":
    label,rev = os.environ["DRAW"],os.environ["GITHUB_SHA"]
    key = os.environ["GITHUB_RUN_ID"]+"-"+os.environ["GITHUB_RUN_ATTEMPT"]
    require(os.environ["RAY_REV"]==RAY,"wrong Ray revision")
    target = Path("before-"+label+".json")
    if sys.argv[1:]==["before"]:
        source()
        old = replay(load())
        require(old["method"]=="keep-plain" and old["engine"]=="leave-unchanged","parent review")
        data = draw(label,rev,key,False)
        rows,_ = audit(data,label,rev,key,False,order())
        ticket = dict(parent=PIN,early=data,source=fingerprint(data),proposal=plan(rows,label),
                      issued_ns=monotonic_ns(),release=False)
        target.write_text(json.dumps(ticket,separators=(",",":")))
        with open(os.environ["GITHUB_OUTPUT"],"a") as out:
            print("pin="+fingerprint(ticket),file=out)
    elif sys.argv[1:]==["future"]:
        ticket = json.loads(target.read_bytes())
        require(fingerprint(ticket)==os.environ["PIN"] and ticket["parent"]==PIN,"precommit mismatch")
        future = draw(label,rev,key,True)
        future["sealed"] = fingerprint(ticket)
        Path("future-"+label+".json").write_text(json.dumps(future,separators=(",",":")))
    else:
        raise ValueError("unknown stage")
