"""Replay expected transactions without calling the writer."""
from collections import Counter
import json
from pathlib import Path
import hashlib
from gateway_audit import DIGESTS
from restart_audit import RUN


def audit(data,*,source_run=RUN,source_digest=DIGESTS["settlement"]):
    raw=Path(__file__).with_name("examples").joinpath(f"settlement-{source_run}.json").read_bytes()
    if hashlib.sha256(raw).hexdigest()!=source_digest:
        raise ValueError("wrong usage source")
    usage=json.loads(raw)
    trace,ticket,_,_=usage["conflict"]
    scope=[source_run,source_digest,trace,ticket,6]
    originals=[["loss/"+key,json.loads(proof)[1],units] for key,units,proof in usage["usage"]]
    if set(data)!={"revoked","applied","race"} or [trace,ticket,1] not in originals:
        raise ValueError("batch")
    prefix=[
        [1,"executor","approve",1,"denied"],[2,"reviewer","approve",1,"accepted"],
        [3,"reviewer","apply",1,"denied"],[4,"reviewer","revoke",1,"accepted"],
        [5,"executor","apply",1,"denied"],[6,"reviewer","approve",2,"accepted"],
        [7,"executor","apply",1,"denied"]]
    result={}
    for mode,trial in data.items():
        if (trial["crash"]!=73 or trial["workers"]!=[0]*5 or trial["after_crash"]!=dict(
                batch=[scope],original=originals,events=prefix,adjustments=[])):
            raise ValueError("crash rollback")
        ledger=trial["final"]
        events=ledger["events"]
        if (ledger["batch"]!=[scope] or ledger["original"]!=originals or events[:7]!=prefix
                or [r[0] for r in events]!=list(range(1,len(events)+1))):
            raise ValueError("original or history")
        commands=[tuple(row[1:4]) for row in events[7:]]
        apply=("executor","apply",2)
        revoke=("reviewer","revoke",2)
        workers=commands[:-2]
        if (commands[-2:]!=[revoke,apply]
                or (mode=="revoked" and workers!=[revoke]+[apply]*5)
                or (mode=="applied" and workers!=[apply]*5)
                or (mode=="race" and Counter(workers)!=Counter([revoke]+[apply]*4))):
            raise ValueError("actors")
        applied=workers[0]==apply
        expected=["accepted"]+["closed" if applied else "denied"]*(len(commands)-1)
        if ([r[4] for r in events[7:]]!=expected
                or ledger["adjustments"]!=([[trace,2,-1]] if applied else [])):
            raise ValueError("late or repeated reversal")
        result[mode]=dict(net=sum(x[2] for x in originals+ledger["adjustments"]),
                          first=workers[0][1],invoice="hold",release=False)
    return result


if __name__=="__main__":
    print("DISPUTE",audit(json.loads(Path("dispute.json").read_text())))
