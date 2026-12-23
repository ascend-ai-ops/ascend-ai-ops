"""Provision a new host from a reviewed veto only. Never transfer local clocks or an open reader."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from alarm_review import require,same
from cut_review import fingerprint
from durable_budget import boot
from sharing_evidence import load,replay,table
from sharing_repeat import denied_table
from sharing_gate import Gate,decode
from sharing_control_review import verify
import sharing_authority as store


def restore(decision,watch,rev,key):
    require(same(decision,verify(watch,rev,key)),"different audit receipt")
    require(watch["authority"]["host"]!=fingerprint(boot()),"not a new host")
    expected,denied = table(replay(load())),denied_table()
    old = Gate(expected,denied)
    with TemporaryDirectory() as root:
        path = Path(root)/"candidate.db"
        store.create(path,key,imported=decision["review"])
        lease = store.claim(path,key,"replacement",0)
        recovered = store.restore_gate(path,key,lease,expected,denied)
        rows = []
        for ev in watch["events"][-3:-1]:
            d,at = decode(ev["rows"]),ev["now"]
            rows.append(dict(memory=old.observe(d,at),restored=recovered.observe(d,at)))
        try:
            store.issue(path,key,lease)
        except ValueError as err:
            require(str(err)=="reader not admitted","unexpected storage error")
        else:
            raise ValueError("unapproved issue")
        return dict(host=fingerprint(boot()),source=fingerprint(decision),rows=rows,state=store.inspect(path,key),
                    direct="refused",release=False)


def audit(d,watch,review,rev,key):
    require(same(review,verify(watch,rev,key)) and d["source"]==fingerprint(review)
            and len(d["host"])==64 and d["host"]!=watch["authority"]["host"]
            and d["direct"]=="refused" and d["release"] is False,"unverified import")
    control = [dict(action=a,reason="eligible",epoch=n,release=False) for n,a in enumerate(("hold","open"))]
    blocked = dict(action="hold",reason="repeat_veto",epoch=0,release=False)
    expected = dict(scope=store.scope(key),generation=1,owner="replacement",sequence=0,ticket=None,reader=None,
                    phase="veto",decision=review["review"])
    require(same(d["rows"],[dict(memory=c,restored=blocked) for c in control])
            and same(d["state"],expected),"different recovery")
    return dict(hosts=2,controllers=3,legacy_opens=1,restored_opens=0,release=False)


if __name__=="__main__":
    watch,review = [json.loads(Path(f).read_bytes()) for f in ("watch.json","decision.json")]
    result = restore(review,watch,*sys.argv[1:])
    print(json.dumps(audit(result,watch,review,*sys.argv[1:]),sort_keys=True))
    Path("handoff.json").write_text(json.dumps(result,separators=(",",":")))
