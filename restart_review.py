"""Independent restart oracle. No imports from controller, reconciler or meter."""
import json
from pathlib import Path
import re
import sys

# Counters sampled by the supervisor with a new connection after waitpid.
FIELDS = "catalog state live out sent active holds files received visits".split()
BREAKS = (
    (0,"charge-ack",  1,"live",   1,1,0,0,0,1,1,1),
    (1,"staged",      2,"pending",1,2,1,1,1,1,1,2),
    (1,"credit-in-tx",2,"pending",1,2,1,1,1,1,1,2),
    (1,"credit-ack",  2,"aborted",1,3,1,0,0,1,2,3),
    (2,"synced",      3,"synced", 1,4,4,1,1,2,4,6),
    (2,"reconciled",  3,"aborted",1,5,4,1,1,1,4,6),
    (2,"reply-lost",  3,"aborted",1,5,4,0,0,1,5,7),
    (4,"drained",     5,"aborted",1,9,8,1,0,1,8,11),
    (5,"indexed",     6,"live",   2,10,10,1,1,2,10,13),
)
SCHEDULE = (
    "staged written synced indexed reconciled drained charge-ack charge-ack",
    "staged credit-in-tx credit-in-tx reconciled drained credit-ack credit-ack charge-ack",
    "staged charge-ack written synced credit-in-tx reconciled reconciled drained reply-lost credit-ack",
    "staged charge-ack written synced denied credit-in-tx reconciled drained credit-ack",
    "staged charge-ack written synced denied credit-in-tx reconciled drained reconciled credit-ack",
    "staged charge-ack written synced indexed reconciled drained",
    "staged charge-ack written synced indexed reconciled drained",
)


def require(condition,label):
    if not condition:
        raise ValueError(label)


def same(a,b):
    return json.dumps(a,sort_keys=True,allow_nan=False)==json.dumps(b,sort_keys=True,allow_nan=False)


def audit(d,commit,run):
    previous = (commit,run)==("ee1ef9ae9804853531f11b5ab6a63f3353d01d7e","51293256042")
    require(d["schema"]==("controller-v1" if previous else "controller-v2") and d["run"]==run and d["commit"]==commit
            and d["archive"]=="f08bf68319a5b5aa550169481d0cd37b7e61ae95733bb55f3d51f42b1261410b"
            and d["release"] is False,"source")
    breaks = list(BREAKS)
    if not previous:
        breaks.insert(4,(2,"result",2,"aborted",1,3,3,1,1,1,3,5))
        breaks[:0] = [(0,"lease-in-tx",0,None,0,0,0,0,0,0,0,0),
                      (0,"assigned",0,None,0,0,0,1,1,0,0,0)]
    require(len(d["exits"])==len(breaks),"missing crash")
    pids = set()
    for crash,(i,point,*numbers) in zip(d["exits"],breaks):
        pid = crash["pid"]
        evidence = dict(zip(FIELDS,numbers))
        if not previous:
            assigned = { "lease-in-tx":0,"assigned":1,"result":3 }.get(point,numbers[0])
            evidence.update(assigned=assigned,dispatched=assigned-int(point=="assigned"))
        require(type(pid)==int and pid>0 and pid not in pids and crash["code"]==-9
                and crash["at"]==[i,point] and same(crash["evidence"],evidence),
                "wrong crash or recovery")
        pids.add(pid)
    observed = []
    for i,labels in enumerate(SCHEDULE):
        if i==5:
            observed.append(["approved","manual"])
        if i:
            observed.append(["approved","storage"])
        if not previous:
            observed.extend([[i,"lease-in-tx"],[i,"assigned"],[i,"result"]] if i else [
                [0,"lease-in-tx"],[0,"lease-in-tx"],[0,"assigned"],[0,"assigned"],[0,"result"]])
            if i==2:
                observed.append([i,"result"])
        observed.extend([i,label] for label in labels.split())
    require(d["observed"]==observed,"injection order")
    require(len(d["training"])==len(d["records"])==7,"attempt count")
    owners = [t[1] for t in d["training"][:2]]
    require(owners[0]!=owners[1] and all(re.fullmatch("[1-9][0-9]*",x) for x in owners),"workers")
    if not previous:
        require(same(d["assignments"],[[i,r[1],1] for i,r in enumerate(d["records"])])
                and same(d["lookups"],[d["training"][2]]),"dispatch or duplicate training")
    steps,objects,sizes,messages = [],[],[],[]
    ids = set()
    for i,(row,attempt) in enumerate(zip(d["records"],d["training"])):
        name,lease,owner,compute,storage,step,digest,state,closed,drained = row
        ids.update([name,lease])
        require(len(ids)==2*i+2 and all(re.fullmatch("[0-9a-f]{32}",x) for x in (name,lease))
                and re.fullmatch("[0-9a-f]{64}",digest),"audit identity")
        live = i in (0,5,6)
        expected = [owners[i%2],1 if i<=4 else 3,2*i+1,len(steps)+1]
        require(same([owner,compute,storage,step],expected)
                and same([state,closed,drained],["live" if live else "aborted","released",1]),"grant")
        require(same(attempt[:4],[i,owner,step,steps[-1][3] if steps else None])
                and (attempt[5:]==([] if previous else [digest]))
                and type(attempt[4])==int and 0<attempt[4]<=8388608,"source step")
        charge = dict(tenant="blue",order="train-1",run=run,event="charge-"+name,units=1,
                      name=name,lease_id=lease,owner=owner,compute=compute,storage=storage,
                      step=step,digest=digest,reverses="")
        messages.append(charge)
        if live:
            steps.append([step,owner,compute,digest])
            objects.append(name)
            sizes.append(attempt[4])
        else:
            messages.append(dict(charge,event="credit-"+name,units=-1,reverses=charge["event"]))
    require(same(d["outbox"],[[m,1] for m in messages]),"missing or altered sender receipt")
    sequence = [0,0,2,2,1,3,4,4,5,6,7,8,9,10]
    inserted = []
    visits = []
    for pos in sequence:
        visits.append([messages[pos]["event"],"duplicate" if pos in inserted else "inserted"])
        if pos not in inserted:
            inserted.append(pos)
    receiver = dict(events=[messages[pos] for pos in inserted],visits=visits)
    require(same(d["receiver"],receiver) and same(d["inbox"],receiver)
            and d["settled"]=="matched","meter evidence")
    require(same(d["steps"],steps) and d["objects"]==sorted(objects)
            and same(d["retained"],[0,(sum(sizes)+1048575)//1048576,3,0]),"file residue")
    require(len(d["proofs"])==3,"restore count")
    for proof,(step,_,_,digest),size in zip(d["proofs"],steps,sizes):
        require((proof["step"],proof["file"],proof["size"])==(step,digest,size),"wrong file")
        for key in ("fields","next_state"):
            require(same(proof[key],dict(model=True,rng=True,adam=True,version=True)),"restore failure")
        ref = proof["reference"]
        require(same(ref,proof["restored"]) and ref["version"]==step+1 and ref["exact_matches"]==32
                and 0<=ref["expected_reward"]<=1 and re.fullmatch("[0-9a-f]{64}",ref["digest"]),
                "comparison")
    return dict(crashes=len(pids),attempts=7,published=len(steps),deliveries=len(visits),
                unique=len(inserted),units=sum(m["units"] for m in receiver["events"]),
                bytes_retained=sum(sizes),release=False)


if __name__=="__main__":
    print(json.dumps(audit(json.loads(Path("restart.json").read_bytes()),*sys.argv[1:])))
