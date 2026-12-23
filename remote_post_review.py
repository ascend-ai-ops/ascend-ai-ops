"""Rebuild the bill, both sides of all deliveries and the outbound acknowledgements."""
import json
from pathlib import Path
import re
import sys

from alarm_review import require,same
from cut_review import boot,fingerprint,reconstruct

MAIL = ("request","window","alive","hold","take","creditable","reverse","settled","report")


def audit(order,messages,rev,key,reviewer):
    bill,timing = reconstruct(order,rev,key)
    seed = fingerprint(order)
    events = [r[2] for r in bill["history"][:6]]
    sender = messages["request"]["host"]
    receiver = messages["window"]["host"]
    hosts = [order["state_audit"]["machine"]["boot"],sender,receiver,reviewer]
    require(all(re.fullmatch("[0-9a-f]{64}",h) for h in hosts) and len(set(hosts))==4,
            "overlapping runner roles")
    require(set(messages)==set(MAIL),"incomplete exchange")
    pid = messages["alive"]["body"]["acked"]["pid"]
    require(type(pid)==int and pid>0,"bad worker")
    bodies = {s:{} for s in MAIL}
    cases = {}
    for case,committed,reported in (("before",False,False),("lost",True,False),("acked",True,True)):
        book,a,b = [fingerprint([seed,case,r])[:32] for r in ("book","old","new")]
        limit = 5 if committed else 4
        rows = [[1,a,m,"inserted"] if i<limit else [2,b,m,"inserted"]
                for i,m in enumerate(events)]

        def pos(n):
            return [n,fingerprint(rows[:n])]

        def state(n,epoch=1,phase="active"):
            return dict(book=book,writer=a if epoch==1 else b,epoch=epoch,phase=phase,
                        plan=fingerprint(events),head=pos(n))

        def snapshot(n,epoch=1):
            writer = a if epoch==1 else b
            checks = [[book,epoch,writer,*pos(n)]]
            return dict(local=dict(history=pos(n),generation=[[epoch,writer]],witness=checks,sender=checks),
                        copy=state(n,epoch,"mirror"))

        def response(n,epoch,duplicate=False):
            receipt = dict(result="duplicate" if duplicate else "inserted",position=n,
                           origin=rows[n-1][:2],delta=0 if duplicate else events[n-1]["units"])
            return dict(receipt=receipt,state=state(n,epoch),
                        tail=[] if n==6 and duplicate else [rows[n-1]])

        request = dict(grant=state(4),message=events[4])
        held = state(limit,phase="held")
        bodies["request"][case] = request
        bodies["window"][case] = dict(held=held,ack=response(5,1) if reported else None,
                                     exit_code=None if committed else 41)
        bodies["alive"][case] = dict(writer=a,pid=pid,running=True,seen=snapshot(5 if reported else 4))
        bodies["hold"][case] = dict(denial="incomplete approval",held=held)
        approval = dict(scope=fingerprint([held,b]),exit_observed=True,operations=True,
                        billing=True,reconciled=pos(limit))
        bodies["take"][case] = dict(writer=b,anchor=pos(4),restored=snapshot(4),
                                   exit=dict(pid=pid,code=42),offline="inactive or stale grant",
                                   message=events[4],approval=approval)
        bodies["creditable"][case] = dict(grant=state(limit,2),correction=response(5,2,committed),
                                         duplicate_grant="not held at reviewed position")
        bodies["reverse"][case] = dict(grant=state(5,2),local=snapshot(5,2),
                                      message=events[5],delayed=request)
        bodies["settled"][case] = dict(late="inactive or stale grant",former_credit="inactive or stale grant",
                                      reversal=response(6,2),duplicate=response(6,2,True),rows=rows)
        bodies["report"][case] = snapshot(6,2)
        ack = messages["window"]["body"][case]["ack"]
        correction = messages["creditable"]["body"][case]["correction"]["receipt"]
        done = messages["settled"]["body"][case]
        # Count money-bearing responses as well as the final database rows.
        returned = (ack["receipt"]["delta"] if ack else 0)+correction["delta"]
        total = sum(row[2]["units"] for row in done["rows"])
        cases[case] = dict(initially_confirmed=limit,additional=correction["delta"],
                           positive_returned=returned,total=total,late=done["late"])
        require(total==4 and returned==(0 if case=="lost" else 1),"multiple or missing positive receipts")
    previous = seed
    for index,step in enumerate(MAIL):
        expected = dict(source=seed,previous=fingerprint(previous),step=step,
                        host=receiver if index%2 else sender,body=bodies[step])
        require(same(messages[step],expected),"invalid "+step+" transcript")
        previous = expected
    return dict(run=key,hosts=len(hosts),cases=cases,training=timing["training"],
                late=timing["late"],meter_ns=timing["meter_ns"],release=False)


if __name__=="__main__":
    rev,key = sys.argv[1:]
    order = json.loads(Path("order.json").read_bytes())
    messages = {s:json.loads(Path(s+".json").read_bytes()) for s in MAIL}
    reviewer = boot()
    result = audit(order,messages,rev,key,reviewer)
    print(json.dumps(result,sort_keys=True))
    Path("exchange.json").write_text(json.dumps(dict(order=order,messages=messages,
        rev=rev,key=key,reviewer=reviewer,result=result),sort_keys=True,separators=(",",":"))+"\n")
