"""Rank eligible parameter blocks using paired, archived CPU observations."""
from array import array
import base64
from hashlib import sha256
import json
from math import prod
from pathlib import Path
import zlib

from numeric_review import audit, require

BASE = "51296944828"
SHA = "5dd0114f41b34e5031665f9bdfa279283205f9e3"


def regions(layout):
    offset = 0
    for name,start,shape in layout:
        require(start==offset and all(type(n)==int and n>0 for n in shape),"invalid layout")
        size = prod(shape)
        if name in ("block.self_attn.in_proj_weight","block.self_attn.in_proj_bias"):
            require(shape[0]==96,"unexpected projection")
            for i,label in enumerate(("query","key","value")):
                yield name+"."+label,start+i*size//3,start+(i+1)*size//3
        else:
            yield name,start,start+size
        offset += size
    require(offset==9380,"truncated layout")


def rank(layout,a,b):
    require(len(a)==len(b)==9380,"wrong weights")
    errors = [(x-y)**2 for x,y in zip(a,b)]
    total = sum(errors)
    if not total:
        return []
    evidence = []
    for name,start,stop in regions(layout):
        mass = sum(errors[start:stop])
        if mass:
            evidence.append(dict(region=name,start=start,stop=stop,share=mass/total,
                                 peak=max(errors[start:stop])**0.5))
    return sorted(evidence,key=lambda item:-item["share"])


def study(layout):
    folder = Path(__file__).with_name("examples")
    summary = json.loads((folder/f"numeric-{BASE}.json").read_bytes())
    audit(summary,SHA,BASE)
    raw = (folder/f"weights-{BASE}.json").read_bytes()
    require(sha256(raw).hexdigest()=="100312c7ee4020a7251e82db393b1b92e23283180a24ab6d2e2ea4eeb62ae179",
            "unknown data")
    samples = json.loads(raw)
    result = {}
    for stage in ("update","policy-3"):
        weights = []
        for tag in "ac":
            data = zlib.decompress(base64.b64decode(samples[tag][stage],validate=True))
            expected = summary["nodes"][tag]["trials"]["native"]["sections"][stage][1]
            require(sha256(data).hexdigest()==expected,"wrong source tensor")
            weights.append(array("f",data))
        result[stage] = rank(layout,*weights)
    return result


def replay():
    """Offline challenger. CPU names are supplied observations, never the outcome."""
    from key_review import audit as key_audit,compare
    from itertools import combinations
    base = Path(__file__).with_name("examples")
    raw = (base/"keys-51298078679.json").read_bytes()
    require(sha256(raw).hexdigest()=="478bd397a6a7e5ecb1d15300bde5f76dfc9e0be36108d91224eb22db72758d01",
            "changed trial")
    report = json.loads(raw)
    findings = key_audit(report,"4585584dc8d51f7060602836eea4132c577b960c","51298078679")
    packed = (base/"weights-51298078679.json").read_bytes()
    require(sha256(packed).hexdigest()=="d328d2a849f44ceeabb79467d05db57d7b08db3a51c73708f4144b4bfa171918",
            "changed weights")
    tensors = {}
    for signature,encoded in json.loads(packed).items():
        payload = zlib.decompress(base64.b64decode(encoded,validate=True))
        require(sha256(payload).hexdigest()==signature,"corrupt vector")
        tensors[signature] = array("f",payload)
    nodes = report["nodes"]
    layout = nodes["a"]["arms"]["native"]["layout"]
    require(all(t["layout"]==layout for node in nodes.values() for t in node["arms"].values()),
            "different tensor ordering")
    prior = study(layout)
    questions = []
    for a,b in combinations("abcd",2):
        for arm,stored in report["deltas"][a+b].items():
            x,y = [tensors[nodes[tag]["arms"][arm]["flat"]] for tag in (a,b)]
            require(compare(x,y)==stored,"independent float replay")
        same_cpu = nodes[a]["cpu"]==nodes[b]["cpu"]
        identical = report["deltas"][a+b]["native"]["changed"]==0
        if same_cpu!=identical:
            questions.append(dict(pair=a+b,same_cpu=same_cpu,exact=identical,
                                  hold=["initial","samples","library","threads"],
                                  observe=["exposed_cpu_features","loaded_kernels","matrix_layout"],
                                  anchor="fresh_parameter_comparison"))
    return dict(hotspots={k:v[0] for k,v in prior.items()},findings=findings,
                questions=questions,release=False)


if __name__=="__main__":
    print(json.dumps(replay(),indent=2))
