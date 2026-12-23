"""Predeclared CPU service paths, including a rollback to the pinned baseline."""
from hashlib import sha256
from itertools import product
from pathlib import Path
import json
import sys

from factor_protocol import blocks
from slot_protocol import MS,contract,sha

MODELS = ("decoder","joint")
BACKENDS = ("torch","ort")
CELLS = [m+"-"+e for m,e in product(MODELS,BACKENDS)]
PATHS = CELLS+["decoder-switch","joint-switch","decoder-replace","joint-replace"]
AT = (360*MS,1050*MS)
# Budgets cover the driver decision and the first completed batch after rollback.
BUDGET_MS = 100


def versions(path):
    if path not in PATHS:
        raise ValueError("unknown path")
    model,operation = path.split("-")
    if path in CELLS:
        return [path]
    target = model if operation=="switch" else MODELS[1-MODELS.index(model)]
    return [model+"-torch",target+"-ort",model+"-torch"]


def schedule(seed,sample):
    for index,block in enumerate(b for b in blocks(seed,sample) if b["arm"]=="reserve"):
        order = PATHS[index:]+PATHS[:index]
        if sample=="b":
            order.reverse()
        yield dict(block,order=order)


def expected(i,corrupt=False):
    prompts = [(a,b) for a,b,c in product(range(4),range(4),range(8)) if (a+b+c)%4==0]
    output = bytearray(t for j in range(64) for t in prompts[(j-i)%32])
    if corrupt:
        output[0] = (output[0]+1)%4
    return sha256(output).hexdigest()


def after_probe(epoch,checksum):
    if epoch not in (0,1):
        raise ValueError("closed rollout")
    if checksum==expected(0):
        return 1
    return 2 if epoch==1 else 0


def seal(commit,run):
    parent = contract(commit,run)
    return dict(revision=commit,run=run,order=parent["source"],slo=parent["service"],
                versions={k:versions(k) for k in PATHS},probes=list(AT),
                shape_policy={"paced":"merge","burst":"both"},arm="reserve",
                max_transition_ms=BUDGET_MS,input_tokens=4,output_tokens=2,
                widths=[64,128],runtime=["2.7.1+cpu","2.56.0","1.22.1"],release=False)


if __name__=="__main__":
    policy = seal(*sys.argv[1:])
    Path("slot-seal.json").write_text(json.dumps(policy,sort_keys=True)+"\n")
    print(sha(policy))
