"""Bracket repeated tenant observations with solo controls on each host layout."""
import json
import os
from pathlib import Path
import secrets
import sys
from time import monotonic_ns

from alarm_review import require,same
from bracket_plan import CALIBRATION,layout,sequence,propose
from bracket_review import audit
from cotenant_draw import paired
from cut_review import boot,fingerprint
from forecast_draw import topology
from proposal_replay import order
from topology_draw import solo
from topology_evidence import PIN,load,replay
from topology_review import RAY


def site():
    from ray_ascend.cpu_pools import contrast
    device = topology()
    ids = sorted(os.sched_getaffinity(0))
    device["siblings"] = {str(c):Path(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list")
                           .read_text().strip() for c in ids}
    return dict(host=boot(),topology=device,masks=contrast(ids,device["siblings"]))


def draw(block,rev,key,future,scope):
    seed = secrets.randbelow(2**52) if future else CALIBRATION
    l = layout(block)
    masks = scope["masks"][l]
    data = dict(scope,seed=seed,sampled_ns=monotonic_ns(),block=block,layout=l,rev=rev,
                ray=RAY,key=key,samples=[])
    for i,p in enumerate(sequence(block,future)):
        require(same(scope,site()),"site changed before measurement")
        pair = fingerprint([rev,key,block,seed,l,p,i])
        t = solo(masks["shared"],pair) if p=="solo" else paired(p,"table",masks,seed,pair)
        data["samples"].append(t)
        print(block,l,future,p,flush=True)
    require(same(scope,site()),"site changed before seal")
    return data


if __name__=="__main__":
    sys.path.insert(0,"ray-source")
    stage,index = sys.argv[1:]
    block,rev = os.environ["DRAW"]+index,os.environ["GITHUB_SHA"]
    key = os.environ["GITHUB_RUN_ID"]+"-"+os.environ["GITHUB_RUN_ATTEMPT"]
    require(os.environ["RAY_REV"]==RAY,"wrong Ray revision")
    target = Path("before-"+block+".json")
    if stage=="before":
        source = load()
        require(replay(source)["release"] is False and source["later"]["B"]["seed"]==CALIBRATION,"wrong parent")
        data = draw(block,rev,key,False,site())
        rows,_ = audit(data,block,rev,key,False,order())
        ticket = dict(parent=PIN,early=data,source=fingerprint(data),choices=propose(rows),
                      issued_ns=monotonic_ns(),release=False)
        target.write_text(json.dumps(ticket,separators=(",",":")))
        with open(os.environ["GITHUB_OUTPUT"],"a") as out:
            print("pin="+fingerprint(ticket),file=out)
    elif stage=="future":
        ticket = json.loads(target.read_bytes())
        require(fingerprint(ticket)==os.environ["PIN"] and ticket["parent"]==PIN,"precommit mismatch")
        scope = {k:ticket["early"][k] for k in ("host","topology","masks")}
        future = draw(block,rev,key,True,scope)
        future["sealed"] = fingerprint(ticket)
        Path("future-"+block+".json").write_text(json.dumps(future,separators=(",",":")))
    else:
        raise ValueError("unknown stage")
