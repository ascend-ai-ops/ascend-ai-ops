"""Independent ordered replay of the contract. Never imports the storage or reader code."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from journey_review import audit as order
from restart_review import require, same


def digest(data):
    return sha256(json.dumps(data,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def check_calls(report,scope,proofs,files):
    size = sum(f[0] for f in files)
    good = [f[1] for f in files]
    require(report["release"] is False and len(report["trail"])==31,"release or event count")
    trail = iter(report["trail"])
    grants,answers = {},{}
    when = epoch = 0
    head = 1
    left = 3
    used = False
    final = bad = None
    def step(op,code=204,key=None,result=None,stale=False):
        nonlocal when,epoch,head,left,used,final,bad
        event = next(trail)
        at = event["at"]
        require(type(at)==int and at>when,"invalid time")
        when = at
        observed = 1 if stale else head
        publication = ticket = None
        if op in ("same","different","restore"):
            head += 1
            publication = good
            if op=="different":
                first = event["publication"][0]
                require(re.fullmatch("[0-9a-f]{64}",first) and first!=good[0]
                        and bad in (None,first),"not a repeatable change")
                bad = first
                publication = [first]+good[1:]
        elif op=="revoke":
            epoch += 1
        elif op=="issue":
            epoch += 1
            used = False
            nonce = event["ticket"]["challenge"]
            require(re.fullmatch("[0-9a-f]{32}",nonce)
                    and all(nonce!=g["challenge"] for g in grants.values()),"reused challenge")
            ticket = dict(scope=scope,epoch=epoch,head=head,challenge=nonce,expires=at+120_000_000_000)
            grants[epoch] = ticket
            answers[epoch] = dict(anchor=scope,challenge=nonce,proofs=proofs)
        else:
            ticket = grants[key] if key else dict(grants[1],scope="foreign")
            require(at<ticket["expires"],"expired trial")
        sent = 0
        if op=="fetch" and code==200:
            sent = size
            left -= 1
            used = True
        submitted = digest(answers[result]) if result else None
        if op=="finish" and code==200:
            final = submitted
        expected = dict(op=op,publication=publication,at=at,epoch=epoch,head=head,observed=observed,
                        status=code,used=used,left=left,accepted=final,sent=sent,ticket=ticket,
                        submission=submitted)
        require(same(event,expected),"wrong storage transition "+op+" at epoch "+str(epoch))

    step("issue")
    step("fetch",403)
    step("same")
    step("fetch",412,1)
    step("issue")
    step("fetch",503,2,stale=True)
    step("revoke")
    step("fetch",403,2)
    step("different")
    step("issue")
    step("fetch",422,4)
    step("restore")
    step("issue")
    step("different")
    step("restore")
    step("fetch",412,5)
    step("issue")
    step("fetch",200,6)
    step("revoke")
    step("finish",403,6,6)
    step("issue")
    step("fetch",200,8)
    step("same")
    step("finish",412,8,8)
    step("issue")
    step("finish",409,9,8)
    step("fetch",200,9)
    step("fetch",409,9)
    step("finish",422,9,8)
    step("finish",200,9,9)
    step("finish",409,9,9)
    require(len(report["reads"])==9 and len(report["submissions"])==6,"response count")
    def verify(response,status,amount):
        elapsed = response["elapsed_ns"]
        require(type(elapsed)==int and elapsed>0 and
                same(response,dict(status=status,received=amount,elapsed_ns=elapsed)),"wire result")
    expected = [[403],[412],[503],[403],[422],[412],[200],[200],[200,409]]
    times = []
    for i,(entry,codes) in enumerate(zip(report["reads"],expected)):
        calls = sorted(entry["calls"],key=lambda c:c["status"])
        require(len(calls)==len(codes),"repeated or missing response")
        for call,status in zip(calls,codes):
            verify(call,status,size if status==200 else 0)
        millis = [entry[k] for k in ("verify_ns","compute_ns")]
        require(all(type(t)==int and (t>0 if i>=6 else t==0) for t in millis),"unaccounted work")
        require(same(entry["answer"],answers[(6,8,9)[i-6]] if i>=6 else None),"wrong recovered state")
        if i>=6:
            times.append([calls[0]["elapsed_ns"]]+millis)
    for reply,status in zip(report["submissions"],[403,412,409,422,200,409]):
        verify(reply,status,0)
    return dict(generations=head,transferred=3*size,batches=3,accepted=1,remaining=left,
                fetch_verify_compute_ns=times,release=False)


def audit(raw,report,commit,run,anchor):
    doc = json.loads(raw)
    require(sha256(raw).hexdigest()==anchor==report["anchor"] and report["run"]==run,"source binding")
    order(doc,commit,run)
    host,reader = report["links"]
    a,b = host["id"],reader["id"]
    require(a!=b and all(re.fullmatch("[0-9a-f]{64}",s) for s in (a,b)),"containers")
    require(same(host,dict(id=a,network="none",mounts=[["/manifest",False],["/source",False]],readonly=True))
            and same(reader,dict(id=b,network="container:"+a,mounts=[],readonly=True)),"isolation")
    proofs = [{k:v for k,v in row.items() if k!="binding"} for row in doc["proofs"]]
    files = [[r["size"],r["digest"]] for r in doc["journey"]["lines"]]
    return check_calls(report,anchor,proofs,files)


if __name__=="__main__":
    print(json.dumps(audit(Path("journey.json").read_bytes(),json.loads(Path("version-check.json").read_bytes()),
                           *sys.argv[1:])))
