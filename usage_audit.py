"""Independent synthetic invoice check. Never authorize payment from this exercise."""
from collections import Counter
import json
from uuid import UUID


def audit_usage(data,restart,sha):
    if (data["commit"]!=sha or restart["commit"]!=sha or data["release"] is not False
            or data["pod"]!=restart["pods"][1] or restart["interrupted"]!=503):
        raise ValueError("wrong replacement")
    orders={rid:(route,result) for rid,_,route,_,_,result in restart["rows"]}
    if (len(orders)!=30 or len(restart["rows"])!=30
            or {k for k,(_,v) in orders.items() if v is None}!={"10"}):
        raise ValueError("wrong pending set")
    tickets=dict(data["tickets"])
    if (len(data["tickets"])!=30 or tickets.keys()!=orders.keys()
            or len({UUID(t) for t in tickets.values()})!=30):
        raise ValueError("ticket mismatch")
    receipts={}
    for trace,ticket,route,label in data["proof"]:
        window,rid=trace.split("/")
        if (window!="loss" or tickets.get(rid)!=ticket or rid in receipts
                or orders[rid][0]!=route or orders[rid][1] not in (None,label) or label!="repair"):
            raise ValueError("unmatched completion")
        receipts[rid]=[trace,ticket,route,label]
    billed=Counter()
    for rid,units,evidence in data["usage"]:
        if (rid not in receipts or type(units) is not int or units!=1
                or json.loads(evidence)!=receipts[rid]):
            raise ValueError("invalid unit")
        billed[rid]+=units
    if billed!=Counter(orders.keys()):
        raise ValueError("missing or repeated usage")
    late=receipts["10"]
    if (data["conflict"]!=late[:-1]+["bill"] or len(data["disputes"])!=1
            or data["disputes"][0][0]!="10" or json.loads(data["disputes"][0][1])!=data["conflict"]):
        raise ValueError("lost dispute")
    first,pending,posted,replay,hold,old,renew,reused,active=data["actions"]
    if (first!=["posted"]*29 or (pending,posted,replay)!=("pending","posted","duplicate")
            or hold!=[5,"hold"] or active!=[6,"active"]
            or (old,renew,reused)!=("denied","renewed","denied")
            or data["stale"]!=["denied","denied"]
            or data["freeze"]!=["conflict","frozen","denied",[6,"disputed"]]):
        raise ValueError("renewal or dispute")
    expected=Counter(map(tuple,restart["backend"]))
    for phase,begin in (("resumed",31),("held",41)):
        if len(data[phase])!=10:
            raise ValueError("missing route sample")
        for i,(w,rid,edge,reply) in enumerate(data[phase],begin):
            route="next" if i==40 else "stable"
            if ((w,rid,edge)!=("loss",str(i),"edge-a" if i%2 else "edge-b")
                    or reply!=dict(status="ok",label="repair",revision=route)):
                raise ValueError("wrong routing")
            expected[route,f"loss/{rid}"]+=1
    if Counter(map(tuple,data["backend"]))!=expected:
        raise ValueError("re-delivery")
    return dict(recorded=sum(billed.values()),disputed=[late[0]],invoice="hold",release=False)
