"""Check the preregistered bias-gradient intervention and isolate residual drift."""
from array import array
from hashlib import sha256
from itertools import combinations
import json
from math import fsum, isfinite
from pathlib import Path
import re
import sys

ARMS = ("native","native_zero","mkl","mkl_zero")


def require(value,reason):
    if not value:
        raise ValueError(reason)


def compare(x,y):
    require(len(x)==len(y)==9380 and all(map(isfinite,x)) and all(map(isfinite,y)),"tensor")
    changes = [abs(a-b) for a,b in zip(x,y)]
    inside = changes[3808:3840]
    outside = changes[:3808]+changes[3840:]
    return dict(peak=max(changes),key=max(inside),rest=max(outside),
                changed=sum(v>0 for v in changes),rest_changed=sum(v>0 for v in outside),
                key_squared=fsum(v*v for v in inside),rest_squared=fsum(v*v for v in outside))


def validate(node,commit,run,tag):
    require(node["commit"]==commit and node["run"]==run and node["tag"]==tag
            and node["cpu"] and node["release"] is False
            and re.fullmatch("sha256:[0-9a-f]{64}",node["image"])
            and node["torch"]=="2.7.1+cpu" and re.fullmatch("[0-9a-f]{64}",node["lib"])
            and node["trainer"]=="d5d9c45029ced9c09085490987f017ad3db6b3e0e6fb8abf5104f9b9b95aa5f1"
            and node["harness"]=="33c6f1d368af010b18fb9cb0f2d2027abb59f7608e0d69122fedd40abd71eb2e","source")
    arms = node["arms"]
    require(set(arms)==set(ARMS)|{"plain"},"settings")
    for name,item in arms.items():
        require(item["layout"]==arms["native"]["layout"]
                and item["layout"][3]==["block.self_attn.in_proj_bias",3776,[96]]
                and item["width"]==32 and item["heads"]==4 and item["threads"]==1
                and item["steps"]==(0 if name=="plain" else 63)
                and item["mkl"]==("COMPATIBLE" if name.startswith("mkl") else None)
                and item["initial"]==arms["native"]["initial"],"intervention")
        require((item["key_nonzero"]==0)==name.endswith("_zero")
                and (name=="plain" or 0<item["key_grad_max"]<1),"gradient scope")
        require(len(item["sampled"])==3 and [s["version"] for s in item["scores"]]==[1,2,3,4]
                and all(0<=s["expected_reward"]<=1 and 0<=s["exact_matches"]<=32
                        for s in item["scores"]),"quality")
    for field in ("losses","sampled","scores","flat"):
        require(arms["plain"][field]==arms["native"][field],"observer changed baseline")


def audit(data,commit,run):
    nodes = data["nodes"]
    require(set(nodes)==set("abcd") and data["release"] is False,"site set")
    for tag,node in nodes.items():
        validate(node,commit,run,tag)
        require(node["lib"]==nodes["a"]["lib"] and
                node["arms"]["native"]["initial"]==nodes["a"]["arms"]["native"]["initial"],
                "incompatible libraries or weights")
    pairs = ["".join(z) for z in combinations("abcd",2)]
    require(set(data["deltas"])==set(pairs),"missing pair")
    for pair,rows in data["deltas"].items():
        require(set(rows)==set(ARMS),"unnamed setting")
        for arm,r in rows.items():
            same = nodes[pair[0]]["arms"][arm]["flat"]==nodes[pair[1]]["arms"][arm]["flat"]
            require(r["peak"]==max(r["rest"],r["key"]) and (r["peak"]==0)==same
                    and all(isfinite(v) and v>=0 for v in r.values())
                    and 0<=r["rest_changed"]<=r["changed"]<=9380 and r["changed"]-r["rest_changed"]<=32
                    and r["rest_changed"]<=9348 and r["key_squared"]>=r["key"]**2
                    and r["rest_squared"]>=r["rest"]**2,"delta")
            if arm.endswith("_zero"):
                require(r["key"]==r["key_squared"]==0 and r["changed"]==r["rest_changed"],"mask")
    findings = {}
    for key in ("native","mkl"):
        alt = key+"_zero"
        differing = [p for p in pairs if nodes[p[0]]["cpu"]!=nodes[p[1]]["cpu"]]
        reasons = []
        if not differing:
            reasons.append("no_cross_model_pair")
        for p in differing:
            x,y = data["deltas"][p][key],data["deltas"][p][alt]
            if not x["peak"] or y["peak"]>0.01*x["peak"]:
                reasons.append("insufficient_peak_reduction/"+p)
            if y["rest"]>x["rest"] or y["rest_squared"]>x["rest_squared"]:
                reasons.append("residual_regression/"+p)
        for tag,node in nodes.items():
            x,y = node["arms"][key],node["arms"][alt]
            if any(a[1:]!=b[1:] for a,b in zip(x["sampled"],y["sampled"])):
                reasons.append("actions/"+tag)
            if any(b["expected_reward"]<a["expected_reward"] or b["exact_matches"]<a["exact_matches"]
                   for a,b in zip(x["scores"],y["scores"])):
                reasons.append("quality/"+tag)
        findings[key]=dict(contrasts=differing,objections=reasons,release=False)
    return findings


def build(commit,run):
    nodes,values = {},{}
    for tag in "abcd":
        folder = Path("inputs")/("keys-"+tag)
        node = json.loads((folder/"key.json").read_bytes())
        validate(node,commit,run,tag)
        nodes[tag] = node
        for arm,row in node["arms"].items():
            raw = (folder/(arm+".bin")).read_bytes()
            require(len(raw)==9380*4 and sha256(raw).hexdigest()==row["flat"],"raw digest")
            values[tag,arm] = array("f",raw)
    deltas = {a+b:{arm:compare(values[a,arm],values[b,arm]) for arm in ARMS}
              for a,b in combinations("abcd",2)}
    return dict(nodes=nodes,deltas=deltas,release=False)


if __name__=="__main__":
    report = build(*sys.argv[1:])
    summary = audit(report,*sys.argv[1:])
    Path("keys.json").write_text(json.dumps(report,separators=(",",":")))
    print(json.dumps(summary))
