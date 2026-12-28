"""Rebuild the expected journal independently from the previously audited sender."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from alarm_review import require,same
from fork_review import anchor,audit as verify_original

ORIGINAL = ("51300143809","a43364312cb30f98f633d51664ac8fc8de04fc19",
            "2ef6b5ba9e0c5d4f4d547e0de526683cbf2fba917d68114f6a15c8aca89b6dc0")


def review(record):
    number,revision,digest = ORIGINAL
    raw = Path(__file__).with_name("examples").joinpath("fork-"+number+".json").read_bytes()
    require(sha256(raw).hexdigest()==digest,"source changed")
    src = json.loads(raw)
    original = verify_original(src,revision,number)
    book = src["fork"]["book"]
    a,b = src["fork"]["writers"]
    messages = {msg["event"]:msg for msg,_ in src["outbox"]}
    visits = [[1,a,messages[key],status] for key,status in src["receiver"]["visits"]]
    early,full = anchor(visits[:12]),anchor(visits)
    def state(progress,witness,ack,epoch=1,writer=a):
        return dict(history=progress,generation=[[epoch,writer]],
                    witness=[[book,epoch,writer,*witness]],sender=[[book,epoch,writer,*ack]])
    require(same(record["record"],dict(state=state(full,full,full),statuses=[x[3] for x in visits])),
            "missing sender receipts")
    retried = visits[12][2]
    cases = []
    for reference,error in ((full,"receipt history or authority diverged"),(early,"divergent history")):
        frozen = state(early,reference,full)
        cases.append(dict(before=frozen,after=frozen,reasons=[error]*4+["witness binding mismatch"]))
    require(same(record["rollback"],dict(baseline=[2,b,retried,"inserted"],cases=cases)),
            "unproven rollback or changed ledger")
    visits.append([2,b,retried,"duplicate"])
    end = anchor(visits)
    require(same(record["restore"],dict(stale="inactive writer",history=visits,
            state=state(end,end,end,2,b))),"missing or double-counted charge")
    return dict(deliveries=len(visits),unique=len(messages),net=original["units"],
                original_redelivery="inserted",restored_redelivery="duplicate",rejected=11,release=False)


def check(data,sha,key):
    require(data["commit"]==sha and data["run"]==key,"unrelated run")
    nodes = data["nodes"]
    require(len(nodes)==3 and [n["phase"] for n in nodes]==["record","rollback","restore"] and
            len({n["id"] for n in nodes})==3,"missing restarted process")
    mounts = nodes[0]["mounts"]
    require(set(mounts)=={"/history","/external","/sender"} and len(set(mounts.values()))==3
            and all(re.fullmatch("[0-9a-f]{64}",v) for v in mounts.values()),"missing independent mounts")
    for node in nodes:
        require(re.fullmatch("[0-9a-f]{64}",node["id"]) and node["network"]=="none" and
                node["mounts"]==mounts and same(node["exit"],0),"container provenance")
    return review(data["results"])


if __name__=="__main__":
    print(json.dumps(check(json.loads(Path(sys.argv[1]).read_bytes()),*sys.argv[2:]),sort_keys=True))
