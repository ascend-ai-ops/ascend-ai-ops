"""Independent replay for the two controlled ingress experiments."""
from collections import Counter
import hashlib
import json
from pathlib import Path

RUN = "51185610691"
DIGESTS = {
    "settlement": "3fa3d75ac4e8e80e2b4a14d6bed91585024fcef1b924bcd26724b3d4b261d1a6",
    "proxy": "27802f1d1aa4a5ac6b14831e6277afdd5aa6cdde2902cb45de68bdb3b109c6c9",
    "canary": "43394971fc4fea139ea17fb589f5adb724e24eae120ebea2aff370662ec08e1f",
}


def receipt(name):
    raw = (Path(__file__).parent / "examples" / f"{name}-{RUN}.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGESTS[name]:
        raise ValueError("changed receipt")
    return json.loads(raw)


def check_gateway(data, sha):
    if data["commit"] != sha or data["release"] is not False or data["waiting"] != [["10"]]:
        raise ValueError("run or pending set")
    ledger = data["ledger"]
    cut = ledger["windows"][1][2]
    if type(cut) is not int or ledger["windows"] != [["cap","active",None],["drain","manual",cut]]:
        raise ValueError("takeover")
    expected = {(w,str(i)) for w,n in (("cap",40),("drain",30)) for i in range(1,n+1)}
    winners = {}
    duplicates = Counter()
    for w,rid,edge,reply in data["responses"]:
        key = w,rid
        if key not in expected or edge not in ("edge-a","edge-b"):
            raise ValueError("client scope")
        if reply == {"status":"duplicate"}:
            duplicates[w,rid,edge] += 1
        elif key in winners:
            raise ValueError("two deliveries")
        else:
            winners[key] = edge,reply
    retries = [("cap",str(i)) for i in range(1,11)] + [("drain","10")]
    if winners.keys() != expected or duplicates != Counter(
            (w,r,"edge-b" if winners[w,r][0]=="edge-a" else "edge-a") for w,r in retries):
        raise ValueError("missing or incorrect retry")
    for w,r in expected:
        if (w,r) not in retries and winners[w,r][0] != ("edge-a" if int(r)%2 else "edge-b"):
            raise ValueError("wrong ingress")
    deliveries = Counter()
    samples = Counter()
    pending = []
    later = []
    seen = Counter()
    for w,rid,edge,seq,protected,route,start,end,result in ledger["calls"]:
        key = w,rid
        if key not in expected or not 0 < start < end or result != "repair":
            raise ValueError("invalid reservation")
        seen[w,seq] += 1
        if protected != int(w=="drain" and rid in {"2","12","22"}):
            raise ValueError("protection")
        candidate = not protected and seq % 10 == 0 and seq <= 30 and start < cut
        if route != ("next" if candidate else "stable"):
            raise ValueError("global budget or revocation")
        if candidate:
            samples[w] += 1
        if winners.pop(key,None) != (edge,dict(status="ok",revision=route,label=result)):
            raise ValueError("request mismatch")
        deliveries[route,w+"/"+rid] += 1
        if start < cut < end:
            pending.append((w,rid,route,end))
        if start > cut:
            later.append((w,int(rid),route,end))
        elif (w=="drain" and int(rid)>10) or start==cut:
            raise ValueError("request before takeover")
    if winners or seen != Counter((w,int(r)) for w,r in expected):
        raise ValueError("reservation coverage")
    if deliveries != Counter(map(tuple,data["backend"])):
        raise ValueError("backend mismatch")
    if (len(pending)!=1 or pending[0][:3]!=("drain","10","next")
            or {(w,i,r) for w,i,r,_ in later}!={("drain",i,"stable") for i in range(11,31)}
            or any(t>=pending[0][3] for *_,t in later)):
        raise ValueError("drain interval")
    return dict(delivered=sum(deliveries.values()), rejected=sum(duplicates.values()),
                samples=dict(samples), during_drain=len(later))
