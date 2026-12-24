"""Collect a resident-only control between paired placements on the same runner."""
import json
import os
from pathlib import Path
import secrets
import sys
from tempfile import TemporaryDirectory
from time import monotonic_ns

from alarm_review import require
from attention_plan import SEED
from command_job import docker
from cotenant_draw import cpus,paired
from cotenant_evidence import PIN,load,replay
from cut_review import boot,fingerprint
from forecast_draw import topology
from proposal_replay import order
from topology_review import RAY,audit,sequence


def solo(mask,pair):
    with TemporaryDirectory() as tmp:
        opened = monotonic_ns()
        docker("run","--rm","--network","none","--memory=4g","--memory-swap=4g",
               "--cpu-period=10000","--cpu-quota=10000",cpus(mask),"--volume",tmp+":/sync",
               "-e","GITHUB_SHA","-e","PAIR="+pair,"query","python","-B","cotenant_trial.py","solo")
        return dict(opened=opened,closed=monotonic_ns(),pair=pair,
                    resident=json.loads((Path(tmp)/"resident.json").read_bytes()))


def draw(label,rev,key,held):
    sys.path.insert(0,"ray-source")
    from ray_ascend.cpu_pools import contrast
    seed = secrets.randbelow(2**52) if held else SEED
    device = topology()
    ids = sorted(os.sched_getaffinity(0))
    device["siblings"] = {str(c):Path(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list")
                           .read_text().strip() for c in ids}
    masks = contrast(ids,device["siblings"])
    data = dict(seed=seed,sampled_ns=monotonic_ns(),label=label,host=boot(),topology=device,rev=rev,
                ray=RAY,key=key,masks=masks,samples=[])
    for layout,pool in sequence(label,held):
        pair = fingerprint([key,label,seed,layout,pool])
        sample = (solo(masks[layout]["shared"],pair) if pool=="solo" else
                  paired(pool,"table",masks[layout],seed,pair))
        data["samples"].append(sample)
        print(label,held,layout,pool,flush=True)
    return data


def proposal(rows):
    result = {}
    for layout,group in rows.items():
        result[layout] = {}
        for arm,row in group.items():
            out = result[layout][arm] = {}
            for pool in ("shared","apart"):
                v = row[pool]
                n = v["resident"]
                ok = v["viable"] and n>=60
                out[pool] = dict(apart=ok and n*100>=90*row["apart"]["resident"],
                                 solo=ok and n*100>=90*row["solo"])
    return result


if __name__=="__main__":
    label,rev = os.environ["DRAW"],os.environ["GITHUB_SHA"]
    key = os.environ["GITHUB_RUN_ID"]+"-"+os.environ["GITHUB_RUN_ATTEMPT"]
    require(os.environ["RAY_REV"]==RAY,"wrong Ray revision")
    target = Path("before-"+label+".json")
    if sys.argv[1:]==["before"]:
        require(not replay(load())["repeat"],"parent promotion changed")
        data = draw(label,rev,key,False)
        rows,_ = audit(data,label,rev,key,False,order())
        ticket = dict(parent=PIN,early=data,source=fingerprint(data),proposal=proposal(rows),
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
