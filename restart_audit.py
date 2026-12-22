"""Reconcile a replacement writer with the preceding manual cut and backend traces."""
from collections import Counter
import hashlib
import json
from pathlib import Path
from uuid import UUID

RUN = "51185610691"
DIGEST = "c75dd785620f175526e21ec4d5ea5e83a54470b5135d4ee778d8a8130d2a0118"


def read_restart():
    raw = Path(__file__).with_name("examples").joinpath(f"recovery-{RUN}.json").read_bytes()
    if hashlib.sha256(raw).hexdigest()!=DIGEST:
        raise ValueError("changed recovery evidence")
    return json.loads(raw)


def reconcile(data, gateway, sha):
    if (data["commit"]!=sha or gateway["commit"]!=sha or data["release"] is not False
            or data["interrupted"]!=503 or data["before"]!=["next","loss/10"]):
        raise ValueError("wrong incident")
    old,new=map(UUID,data["pods"])
    if old==new or not old.int or not new.int:
        raise ValueError("pod identity")
    prior=gateway["ledger"]["windows"]
    manual=prior[1][2]
    before,after=data["windows"]
    fence=after[0][2]
    if (before!=prior+[["loss","active",None]] or data["manual"]!=manual
            or after!=[["cap","hold",fence],["drain","manual",manual],["loss","hold",fence]]
            or type(fence) is not int or fence<=max(row[7] for row in gateway["ledger"]["calls"])):
        raise ValueError("lost or inconsistent policy")
    if data["probes"]!=["duplicate","duplicate","denied","denied"]:
        raise ValueError("unexpected replay")
    expected=Counter()
    if len(data["rows"])!=30:
        raise ValueError("request count")
    previous=max(row[7] for row in gateway["ledger"]["calls"])
    for i,(rid,seq,route,start,end,label) in enumerate(data["rows"],1):
        destination="next" if i==10 else "stable"
        if (type(seq) is not int or (rid,seq,route)!=(str(i),i,destination)
                or type(start) is not int or start<=previous):
            raise ValueError("incorrect reservation")
        expected[destination,f"loss/{i}"]+=1
        if i==10:
            if start>=fence or (end,label)!=(None,None):
                raise ValueError("unconfirmed result")
            previous=fence
        else:
            if type(end) is not int or end<=start or label!="repair":
                raise ValueError("bad stable receipt")
            previous=end
    if Counter(map(tuple,data["backend"]))!=expected:
        raise ValueError("repeated or missing delivery")
    return {"known":29,"unresolved":["loss/10"],"post_restart_candidates":0}


if __name__=="__main__":
    from gateway_audit import receipt,check_gateway
    SHA=json.loads(Path(__file__).with_name("platform.lock.json").read_text())["repositories"]["ascend-serving"]["commit"]
    proxy=receipt("proxy")
    check_gateway(proxy,SHA)
    print(reconcile(read_restart(),proxy,SHA))
