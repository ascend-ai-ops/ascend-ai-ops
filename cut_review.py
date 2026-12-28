"""Reconstruct the closed book from Ray receipts and the actual revised, reversed bill."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from alarm_review import require,same
from takeover_review import inspect


def boot():
    return sha256(Path("/proc/sys/kernel/random/boot_id").read_bytes()).hexdigest()


def fingerprint(data):
    return sha256(json.dumps(data,sort_keys=True,allow_nan=False,separators=(",",":")).encode()).hexdigest()


def reconstruct(order,rev,key):
    run = key+"-A-bounded-warm-sliced"
    timing = inspect(order,rev,run,"warm",bounded=True)
    require(timing["training"]==4 and order["order"]["outcomes"]==["pending","pending","matched","matched"],
            "unsettled order")
    old,new = order["owners"][2:]
    steps = order["steps"]
    require(order["inflight"]["attempt"]["digest"]==steps[2][3],"unmatched withdrawn attempt")
    book = fingerprint(["book",run])[:32]
    writer = fingerprint(["writer",run])[:32]
    history = []
    for index,(event,n,owner,epoch,units) in enumerate([
            ("step-1",1,old,1,1),("step-2",2,old,1,1),("step-3",3,old,1,1),
            ("step-4",4,new,5,1),("replacement",3,new,5,1),("cancel",3,old,1,-1),
            ("cancel",3,old,1,-1)]):
        cancelled = units<0
        name = fingerprint([run,"step-3" if cancelled else event])[:32]
        line = dict(tenant="blue",order="train-1",run=run,step=n,units=units,owner=owner,
                    event=event,reverses="step-3" if cancelled else "")
        require(same(order["order"]["meter"][index],dict(epoch=epoch,line=line)),"wrong sender line")
        msg = dict(line,name=name,lease_id=fingerprint([run,owner,epoch])[:32],
                   event=("credit-" if cancelled else "charge-")+name,
                   reverses="charge-"+name if cancelled else "",compute=epoch,storage=1,
                   digest=steps[n-1][3])
        history.append([1,writer,msg,"duplicate" if index==6 else "inserted"])
    return dict(book=book,writer=writer,history=history,head=[7,fingerprint(history)]),timing


def _issuance(packet,rev,key,host):
    order = packet["order"]
    expected,timing = reconstruct(order,rev,key)
    origin = order["state_audit"]["machine"]["boot"]
    require(host!=origin and same(packet["accepted"],expected),"sender disagrees with journal")
    early = [4,fingerprint(expected["history"][:4])]
    require(same(packet["counterexample"],dict(prior=early,result="inserted",net=5)),
            "missing repeat acceptance")
    doc = dict(**expected,rev=rev,run=order["order"]["run"],status="closed",origin=origin,issuer=host,
               source=fingerprint(packet))
    return doc,timing


def issue(packet,rev,key,host):
    return _issuance(packet,rev,key,host)[0]


def audit(packet,doc,result,rev,key,reviewer,pin):
    expected,timing = _issuance(packet,rev,key,doc["issuer"])
    require(same(expected,doc) and fingerprint(doc)==pin,"issuer or pin")
    hosts = (doc["origin"],doc["issuer"],result["host"],reviewer)
    require(len(set(hosts))==4 and all(re.fullmatch("[0-9a-f]{64}",h) for h in hosts),"host reuse")
    rows = doc["history"]
    old = [4,fingerprint(rows[:4])]
    early = dict(head=old,progress=old,sender=old)
    recovery = dict(head=doc["head"],progress=doc["head"],sender=doc["head"])
    answers = [dict(result="already_recorded",position=n,event=rows[n-1][2]["event"],
                    head=doc["head"],additional_units=0) for n in (5,6,6)]
    reasons = dict(missing="missing confirmation",mismatched="wrong confirmation",scope="wrong scope",
                   rollback="outside closed history",conflict="unknown or conflicting receipt",
                   lost_after_read="missing confirmation",missing_file="unavailable recovery copy",
                   old_promote="closed copy requires independent receipt",
                   old_commit="closed copy requires independent receipt",
                   new_promote="closed copy requires independent receipt",
                   new_commit="closed copy requires independent receipt")
    require(same(result,dict(host=hosts[2],rev=rev,key=key,pin=pin,before=early,after=early,
                             restored=recovery,again=recovery,answers=answers,rejections=reasons)),
            "mutated archive, incorrect hold or recovery")
    total = sum(m["units"] for _,_,m,status in rows if status=="inserted")
    require(total==4,"wrong effective total")
    return dict(run=key,hosts=len(hosts),deliveries=len(rows),effective=total,
                stale_replay_total=packet["counterexample"]["net"],denials=len(reasons),
                lookups=len(answers),extra=sum(r["additional_units"] for r in answers),
                alarm_late=timing["late"],meter_ns=timing["meter_ns"],release=False)


if __name__=="__main__":
    rev,key,pin = sys.argv[1:]
    packet,doc,result = [json.loads(Path(n+".json").read_bytes()) for n in ("packet","cut","result")]
    reviewer = boot()
    report = audit(packet,doc,result,rev,key,reviewer,pin)
    Path("audit.json").write_text(json.dumps(dict(reviewer=reviewer,pin=pin,report=report),sort_keys=True))
    print(json.dumps(report,sort_keys=True))
