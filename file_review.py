"""Independently reconstruct visibility, storage and billable step history."""
import json
from pathlib import Path
import re
import sys


def require(ok,label):
    if not ok:
        raise ValueError(label)


def audit(data,commit,run):
    require(data["commit"]==commit and data["run"]==run and data["release"] is False and
            data["archive"]=="f08bf68319a5b5aa550169481d0cd37b7e61ae95733bb55f3d51f42b1261410b",
            "source")
    previous = commit=="b42bdad56a7a603ed2b16725694804a82de34441" and run=="51290141887"
    require(("schema" not in data if previous else data.get("schema")==2),"wrong schema")
    attempts = []
    cases = ["seed","storage-written","manual-synced","renew-synced","kill-synced",
             "kill-indexed","resume"]
    require([r["case"] for r in data["rows"]]==cases,"experiment order")
    a,b = [r["owner"] for r in data["rows"][:2]]
    require(a!=b and all(re.fullmatch("[1-9][0-9]*",owner) for owner in (a,b)),"trainer identities")
    visible,steps,leases,holds,meter = [],[],[],[],[]
    names = set()
    attempted = 0
    discarded = 0
    for i,r in enumerate(data["rows"]):
        epoch = 2*i+1
        storage = epoch if previous or not i else epoch+2
        owner = (a,b)[i%2]
        step = len(visible)+1
        success = i in (0,5,6)
        expected = (owner,storage,step,visible[-1][1] if visible else None)
        require((r["owner"],r["epoch"],r["step"],r["source"])==expected,"continuation")
        require(r["compute"]==(["manual",6] if i==2 else ["auto",epoch])
                and r["storage"]=={1:[0,storage+1],3:[1,storage+2]}.get(i,[1,storage]),"authority")
        name,digest,size = r["name"],r["digest"],r["size"]
        require(re.fullmatch("[0-9a-f]{32}",name) and name not in names
                and re.fullmatch("[0-9a-f]{64}",digest) and type(size)==int
                and 0 < size <= 8388608,"private object")
        names.add(name)
        attempted += size
        require(r["unchecked"]==(digest if i in (1,2,3) else None),"control")
        require(r["exit"]==(-9 if i in (4,5) else 0),"process")
        events = [["written",visible]]
        if i!=1:
            events.append(["synced",visible])
        if success:
            visible = visible+[[step,digest,size,name]]
            steps.append([step,owner,epoch,digest])
            events.append(["indexed",visible])
            if i!=5:
                events.append(["published duplicate",visible])
        else:
            discarded += size
            if i!=4:
                events.append(["denied",visible])
        require(r["events"]==events and r["visible"]==visible,"reader history")
        require(r["action"]==("kept" if success else "removed")
                and r["before"]==("live" if success else "pending" if i==1 else "synced")
                and r.get("early_drain")== (None if success else "blocked"),"cleanup")
        require(r["objects"]==sorted(item[1:] for item in visible),"unexpected files")
        total = sum(item[2] for item in visible)
        require(r["retained"]==[0,(total+1048575)//1048576,len(visible),0],"storage")
        leases.append([owner,epoch,"released"])
        holds.append(["train-1",storage,1,1])
        line = dict(tenant="blue",order="train-1",run=run,owner=owner,step=step)
        attempts.append([name,owner,epoch,storage,step,digest,"live" if success else "aborted"])
        def entry(record):
            return record if previous else dict(epoch=epoch,storage=storage,name=name,line=record)
        meter.append(entry(dict(**line,event=f"attempt-{i}",units=1,reverses="")))
        if not success:
            meter.append(entry(dict(**line,event=f"reverse-{i}",units=-1,reverses=f"attempt-{i}")))
    require(previous or attempts==data["attempts"],"catalog join")
    require(leases==data["leases"] and holds==data["holds"],"unreleased")
    require(steps==data["steps"] and meter==data["meter"] and data["settled"]=="matched","invoice")
    require(len(data["proofs"])==len(visible),"missing restore")
    for (step,digest,size,_),proof in zip(visible,data["proofs"]):
        require((proof["step"],proof["file"],proof["size"])==(step,digest,size),"restore source")
        for key in ("fields","next_state"):
            require(set(proof[key])=={"model","version","adam","rng"} and
                    all(v is True for v in proof[key].values()),"tensor match")
        ref = proof["reference"]
        require(ref==proof["restored"] and ref["version"]==step+1
                and ref["exact_matches"]==32 and 0<=ref["expected_reward"]<=1
                and re.fullmatch("[a-f0-9]{64}",ref["digest"]),"model comparison")
    return dict(attempts=len(cases),published=len(visible),bytes_written=attempted,
                bytes_removed=discarded,bytes_retained=total,unique_objects=len(names),
                distinct_digests=len({r["digest"] for r in data["rows"]}),
                net_units=sum((line if previous else line["line"])["units"] for line in meter),release=False)


if __name__=="__main__":
    print(json.dumps(audit(json.loads(Path("file-report.json").read_bytes()),*sys.argv[1:])))
