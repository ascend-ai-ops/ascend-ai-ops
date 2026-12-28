"""Independent order oracle. Reconstruct rather than invoke the policy or invoice writer."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from fork_review import audit as training
from restart_review import require, same
from window_review import check_frame

ARCHIVE_RUN = "51312676969"
ARCHIVE_REVISION = "1acf3f8fad78e2dfee89facb85892a1064a04d4e"
ARCHIVE_SHA256 = "348ab6b34a5c263d0e6474d0bb61095d04bcef5a3b1276bada615d9dfa547a79"

CASES = (
    (1,"normal","east","east",200),
    (2,"disconnect","east","west",None),
    (2,"short","west","west",0),
    (2,"reissue","west","west",200),
    (3,"outage","east",None,None),
    (3,"manual",None,None,None),
    (3,"revoke","east","east",403),
    (3,"resume","east","east",200),
)


def copies(lines,count):
    result = []
    for line in lines:
        obj,size,tag = line["digest"],line["size"],line["name"]
        stored = dict(tracking=tag,size=size,object=obj) if line["step"]<=count else None
        result.append(dict(seq=line["step"],tracking=tag,expected=obj,size=size,stored=stored))
    return result


def check_receipts(flow,lines):
    require(len(flow["attempts"])==8 and len(flow["endpoints"])==3,"attempt count")
    require(flow["client"]["binds"]==[],"client source access")
    expected = {(i,side):([],[]) for i in (1,2,3) for side in ("east","west")}
    groups,seen = {},0
    previous,query = flow["start"],0
    require(re.fullmatch("[0-9a-f]{64}",flow["prefix"]),"missing prefix")
    for idx,(attempt,(step,case,origin,dest,status)) in enumerate(zip(flow["attempts"],CASES)):
        seq = idx*2+1
        line = lines[step-1]
        obj = line["digest"]
        first,last = attempt["first"],attempt["last"]
        armed = origin is not None and origin==dest
        require(attempt["step"]==step and attempt["stimulus"]==case
                and attempt["armed"] is armed,"dispatch")
        for n,point,side in [(seq,first,origin),(seq+1,last,dest)]:
            check_frame(point,n,side,groups,obj,4<=n<=8,n==10,n in (11,12))
            require(point["start"]>previous and point["monitor"]["issued"]>query,"clock order")
            previous,query = point["end"],point["monitor"]["at"]
        if origin:
            grants,trace = expected[step,origin]
            expires = first["start"]+10_000_000_000
            if armed:
                expires = min(expires,last["start"]+5_000_000_000)
            state = "used" if status in (0,200) else "cancelled"
            grants.append([seq,obj,expires,state])
            marks = ["reserve"]
            if armed:
                marks.append("arm")
            marks.extend(["served","duplicate"] if state=="used" else ["cancel"])
            if status==403:
                marks.append("revoked")
            for mark in marks:
                bounds = (first["end"],last["start"]) if mark=="reserve" else (last["end"],expires)
                trace.append((seq,mark,*bounds))
        if status is None:
            require(attempt["reply"] is None,"data while held")
        else:
            seen += int(status==200)
            size,actual = {200:(line["size"],obj),0:(4096,flow["prefix"]),
                           403:(0,sha256(b"").hexdigest())}[status]
            require(same(attempt["reply"],dict(status=status,size=size,object=actual,
                    repeat=None if status==403 else 409,orders=copies(lines,seen))),"customer receipt")
    require(same(flow["orders"],copies(lines,3)),"changed saved bytes")
    ids = {flow["client"]["container"]}
    for step,endpoint in enumerate(flow["endpoints"],1):
        for side in ("east","west"):
            ids.add(endpoint["ids"][side])
            ledger = endpoint["logs"][side]
            grants,marks = expected[step,side]
            require(same(ledger["grants"],grants) and len(ledger["trace"])==len(marks),"grant count")
            prev = 0
            for row,(seq,action,low,high) in zip(ledger["trace"],marks):
                require(same(row[:2],[seq,action]) and type(row[2])==int and
                        low<row[2]<high and row[2]>prev,"endpoint timing")
                prev = row[2]
    require(len(ids)==7 and all(re.fullmatch("[0-9a-f]{64}",x) for x in ids),"isolation")


def check_bills(flow,lines):
    events = [e["event"] for e in lines]
    rounds = flow["stages"]
    require(len(rounds)==6,"stages")
    previous = flow["start"]
    for i,(stage,verified) in enumerate(zip(rounds,(0,0,0,2,3,3))):
        require(type(stage["at"])==int and previous<stage["at"]<flow["end"],"retention clock")
        previous = stage["at"]
        publish = dict(added=[] if i else events,posted=events,held=[],disputed=[])
        new = events[:2] if i==3 else events[2:] if i==4 else []
        verify = dict(added=new,posted=events[:verified],held=events[verified:],disputed=[])
        require(same(stage["books"],dict(published=publish,verified=verify))
                and stage["stage"]==min(i+1,5),"bill changed")
    frames = flow["attempts"]
    require(rounds[0]["at"]<frames[0]["first"]["start"]
            and frames[2]["last"]["end"]<rounds[1]["at"]<frames[3]["first"]["start"]
            and frames[-1]["last"]["end"]<rounds[2]["at"],"wrong evidence window")
    require(flow["retention_byte_ns"]==sum(e["size"] for e in lines)*(flow["end"]-flow["start"]),
            "logical retention")


def check_budget(flow,lines):
    amounts = [line["size"] for line in lines]
    cap = sum(amounts)+max(amounts)
    balance = cap
    reference = []
    actions = ("advance","reprobe","reissue","advance","await_observation",
               "await_authority","await_authority","advance")
    for i,(action,epoch) in enumerate(zip(actions,(1,1,1,1,1,2,3,5))):
        step = CASES[i][0]
        debit = amounts[step-1] if action in ("reissue","advance") else 0
        balance -= debit
        reference.append(dict(seq=2*i+1,step=step,action=action,epoch=epoch,debit=debit,
                              observed_bytes=4096 if action=="reissue" else debit,left=balance))
    require(flow["attempts"][-1]["last"]["end"]-flow["start"]<90_000_000_000
            and same(flow["budget"],dict(cap=cap,decisions=reference,
                     restore=dict(action="clean_restore",failed=[3],left=0))),"recovery budget")


def audit(d,commit,run):
    result = training(d,commit,run)
    flow = d["journey"]
    lines = []
    for row,proof in zip([r for r in d["records"] if r[7]=="live"],d["proofs"]):
        event, = [e for e in d["receiver"]["events"] if e["event"]=="charge-"+row[0]]
        require(event["digest"]==proof["file"] and event["step"]==proof["step"],"published step")
        lines.append(dict(event,size=proof["size"]))
    require(len(lines)==len(flow["first_restore"])==3 and same(flow["lines"],lines),"wrong order")
    check_receipts(flow,lines)
    first,last = flow["challenges"]
    require(first!=last and all(re.fullmatch("[0-9a-f]{32}",k) for k in (first,last))
            and flow["stale_attempt"]=="unbound, foreign or replayed recovery evidence","review replay")
    for p,clean,line in zip(flow["first_restore"],d["proofs"],lines):
        subject = {key:line[key] for key in "run tenant order event lease_id compute storage step digest".split()}
        require(same(clean["binding"],dict(subject,challenge=last))
                and same(p["binding"],dict(subject,challenge=first)),"review subject")
        probe = p["random_probe"]
        require(len(probe)==2 and all(re.fullmatch("[0-9a-f]{64}",x) for x in probe)
                and (probe[0]!=probe[1])==(p["step"]==3),"ambient RNG")
        fields = dict(clean["fields"],rng=p["step"]!=3)
        require(same(p,dict(clean,fields=fields,random_probe=probe,binding=p["binding"])),"state vs next update")
    check_bills(flow,lines)
    if (commit,run)!=(ARCHIVE_REVISION,ARCHIVE_RUN):
        check_budget(flow,lines)
    if (commit,run) not in {(ARCHIVE_REVISION,ARCHIVE_RUN),
                            ("107120ab0d6d994e49b1f7c6fcb81325e0821da8","51314060582")}:
        from durable_review import inspect
        result.update(inspect(flow))
    return dict(**result,samples=16,short_bytes=4096,verified_before_retry=2,
                verified_after_retry=3,retention_byte_ns=flow["retention_byte_ns"])


def independent():
    """Read the pinned order with per-review challenges, without running a trial."""
    raw = Path(__file__).with_name("examples").joinpath(f"journey-{ARCHIVE_RUN}.json").read_bytes()
    require(sha256(raw).hexdigest() == ARCHIVE_SHA256, "changed second order")
    data = json.loads(raw)
    audit(data, ARCHIVE_REVISION, ARCHIVE_RUN)
    return data


if __name__=="__main__":
    print(json.dumps(audit(json.loads(Path("journey.json").read_bytes()),*sys.argv[1:])))
