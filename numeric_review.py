"""Offline numerical audit. State hashes and per-stage float32 receipts are distinct."""
from array import array
from hashlib import sha256
from itertools import combinations
import json
from math import isfinite
from pathlib import Path
import re
import sys

LENGTHS = dict(initial=9380,input=480,embedding=15360,attention=15360,norm1=15360,
               linear1=30720,linear2=15360,norm2=15360,logits=1920,logit_grad=1920,
               gradient=9380,exp_avg=9380,exp_avg_sq=9380,update=9380,supervised=9380,
               **{"policy-1":9380,"policy-2":9380,"policy-3":9380})
ARMS = ("native","aten","mkl","both")
OPTIONS = {"native":{},"repeat":{},"plain":{},"aten":{"ATEN_CPU_CAPABILITY":"default"},
           "mkl":{"MKL_CBWR":"COMPATIBLE"},
           "both":{"ATEN_CPU_CAPABILITY":"default","MKL_CBWR":"COMPATIBLE"}}


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def digest(value):
    return bool(re.fullmatch("[0-9a-f]{64}",value))


def inspect_node(data,commit,run,tag):
    require(data["commit"]==commit and data["run"]==run and data["tag"]==tag
            and data["schema"]==1 and data["release"] is False and data["cpu"]
            and data["arch"]=="x86_64" and data["torch"]=="2.7.1+cpu"
            and re.fullmatch("sha256:[0-9a-f]{64}",data["image"])
            and data["trainer"]=="d5d9c45029ced9c09085490987f017ad3db6b3e0e6fb8abf5104f9b9b95aa5f1"
            and data["harness"]=="33c6f1d368af010b18fb9cb0f2d2027abb59f7608e0d69122fedd40abd71eb2e"
            and digest(data["lib"]) and digest(data["config"]),"source")
    trials = data["trials"]
    require(set(trials)==set(OPTIONS),"missing comparison")
    base = trials["native"]
    for name,t in trials.items():
        states = t["stages"]
        score = t["evaluation"]
        require(len(states)==5 and all(map(digest,states)) and digest(t["generated"])
                and t["threads"]==1 and t["options"]==OPTIONS[name]
                and score["digest"]==states[-1] and score["version"]==4
                and 0<=score["expected_reward"]<=1 and 0<=score["exact_matches"]<=32
                and states[0]==base["generated"] and len(t["losses"])==2
                and all(isfinite(v) for v in t["losses"]),"training protocol")
        sections = t["sections"]
        if name=="plain":
            require(not sections,"unexpected hooks")
        else:
            require(list(sections)==list(LENGTHS) and all(
                n==LENGTHS[key] and digest(key_hash) for key,(n,key_hash) in sections.items()),
                "tensor manifest")
        if name in ("plain","repeat"):
            require(all(t[k]==base[k] for k in ("generated","capability","losses","stages","evaluation")),
                    "instrumentation changed result")
    require(base["sections"]==trials["repeat"]["sections"],"non-repeatable trace")


def read_raw(path,manifest):
    raw = path.read_bytes()
    offset = 0
    parts = {}
    for key,(n,signature) in manifest.items():
        chunk = raw[offset:offset+4*n]
        require(len(chunk)==4*n and sha256(chunk).hexdigest()==signature,"corrupt raw")
        values = array("f",chunk)
        require(len(values)==n and all(map(isfinite,values)),"nonfinite trace")
        parts[key] = values
        offset += len(chunk)
    require(offset==len(raw),"trailing tensor data")
    return parts


def delta(left,right):
    out = {}
    for key in LENGTHS:
        a,b = left[key],right[key]
        if a.tobytes()!=b.tobytes():
            count = 0
            worst = (0.,0)
            for i,(x,y) in enumerate(zip(a,b)):
                if x!=y:
                    count+=1
                    if abs(x-y)>worst[0]:
                        worst=abs(x-y),i
            diff,i = worst
            out[key] = [count,diff,i,a[i],b[i]]
    return out


def pairs():
    for a,b in combinations("abc",2):
        for name in ARMS:
            yield a+"."+name,b+"."+name
    for a in "abc":
        for name in ARMS[1:]:
            yield a+".native",a+"."+name


def audit(report,commit,run):
    nodes = report["nodes"]
    require(set(nodes)==set("abc") and report["release"] is False,"site set")
    trials = {}
    for site,node in nodes.items():
        inspect_node(node,commit,run,site)
        for k in ("arch","lib","config","trainer","harness","python","torch"):
            require(node[k]==nodes["a"][k],"inconsistent build "+k)
        for arm,trial in node["trials"].items():
            trials[site+"."+arm] = trial
    require(len({v["stages"][0] for v in trials.values()})==1,"different loaded weights")
    comparisons = report["comparisons"]
    require(set(comparisons)=={a+"/"+b for a,b in pairs()},"missing pair")
    summary = {}
    for a,b in pairs():
        name = a+"/"+b
        data = comparisons[name]
        x,y = trials[a],trials[b]
        changed = [k for k in LENGTHS if x["sections"][k]!=y["sections"][k]]
        require(list(data)==changed and not {"initial","input"}.intersection(data),"bad contrast")
        for key,(n,peak,index,left,right) in data.items():
            require(type(n)==int and 0<=n<=LENGTHS[key] and type(index)==int
                    and 0<=index<LENGTHS[key] and all(map(isfinite,(peak,left,right)))
                    and peak==abs(left-right) and (n==0)==(peak==0),"bad tensor delta")
        for i,k in enumerate(("initial","supervised","policy-1","policy-2","policy-3")):
            require((k in changed)==(x["stages"][i]!=y["stages"][i]),"state mismatch")
        summary[name]=dict(first=changed[0] if changed else None,
                           final_count=data.get("policy-3",[0])[0],
                           final_max=data.get("policy-3",[0,0])[1])
    return summary


def build(commit,run):
    require(sys.byteorder=="little","expected little-endian float32")
    nodes,parts = {},{}
    for tag in "abc":
        path = Path("inputs")/("numeric-"+tag)
        data = json.loads((path/"trace.json").read_bytes())
        inspect_node(data,commit,run,tag)
        nodes[tag] = data
        for arm,row in data["trials"].items():
            if arm!="plain":
                parts[tag+"."+arm] = read_raw(path/(arm+".bin"),row["sections"])
    comparisons = {a+"/"+b:delta(parts[a],parts[b]) for a,b in pairs()}
    return dict(nodes=nodes,comparisons=comparisons,release=False)


if __name__=="__main__":
    doc = build(*sys.argv[1:])
    summary = audit(doc,*sys.argv[1:])
    Path("numeric.json").write_text(json.dumps(doc,separators=(",",":")))
    print(json.dumps(summary))
