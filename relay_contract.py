"""Single order and frozen profile for a CI-scoped cross-runner handoff."""
from hashlib import sha256
import json
import time

from alarm_review import require,same
from lease_ledger import SCOPE
from order_compat import validate,valid


def stamp():
    return [time.monotonic_ns(),time.time_ns()]


def stamp_id(data):
    return sha256(json.dumps(data,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def contract(sha,run):
    return dict(scope=list(SCOPE),run=run,commit=sha,profile="fixed",boundary=2,
                source_epoch=1,target_epoch=3,units=4)


def check_cpu(machine):
    validate(machine)
    require(machine["math"] is True and machine["mkl"]=="COMPATIBLE" and
            all(machine[k] is False for k in ("fastpath","flash","mkldnn"))
            and machine["emulator"].startswith("qemu-x86_64 version"),"execution settings")


def seal(source,sha,run):
    require(same(source["contract"],contract(sha,run)),"order mismatch")
    check_cpu(source["machine"])
    owner = source["owner"]
    require(owner.startswith(source["machine"]["boot"]+"/") and owner.split("/")[-1].isdigit(),
            "source actor")
    require(source["slot"]==[1,0,1] and source["dead"] is True and source["stale"]=="denied"
            and source["blocked"]=="denied" and source["receipts"]==["committed"]*2
            and source["closed"]==[[owner,1,"released"]] and source["lost"]==3,"unfenced source")
    require(len(source["steps"])==2 and len(source["sizes"])==2,"incomplete order")
    for i,row in enumerate(source["steps"],1):
        require(same(row[:3],[i,owner,1]) and valid(row[3]) and
                0<source["sizes"][i-1]<1_000_000,"missing payload identity")
    require(source["steps"][0][3]!=source["steps"][1][3] and
            same(source["prepared"],source["machine"]["baseline"][:3]),"wrong source progress")
    return stamp_id(source)


def eligible(source,target,sha,run):
    seal(source,sha,run)
    check_cpu(target)
    a = source["machine"]
    return a["boot"]!=target["boot"] and same(dict(a,boot="",cpu=""),dict(target,boot="",cpu=""))


def claim(source,target,sha,run):
    require(eligible(source,target,sha,run),"calibration failed")
    return dict(source=stamp_id(source),target=stamp_id(target),epoch=3,run=run,scope=list(SCOPE))


def accept(ledger,source,machine,grant,payloads,sha,run,owner):
    """Initialize a fresh receiver with the two closed source receipts exactly once."""
    require(same(grant,claim(source,machine,sha,run)),"wrong handoff")
    require(owner.startswith(machine["boot"]+"/") and owner.split("/")[-1].isdigit(),"receiver actor")
    require(len(payloads)==2,"checkpoint count")
    for row,blob,size in zip(source["steps"],payloads,source["sizes"]):
        require(len(blob)==size and sha256(blob).hexdigest()==row[3],"checkpoint differs")
    db = ledger.db
    with db:
        db.execute("BEGIN IMMEDIATE")
        if not db.execute("""UPDATE projects SET mode='auto',epoch=3 WHERE tenant=? AND project=?
                           AND epoch=2 AND mode='manual' AND enabled=1""",SCOPE).rowcount:
            raise PermissionError("already accepted or closed")
        if db.execute("SELECT 1 FROM leases").fetchone() or db.execute("SELECT 1 FROM progress").fetchone():
            raise PermissionError("existing local history")
        historical = grant["source"]
        db.execute("INSERT INTO leases VALUES(?,?,1,0,'released')",(historical,source["owner"]))
        for row,blob in zip(source["steps"],payloads):
            db.execute("INSERT INTO progress VALUES(?,?,?,?)",(row[0],historical,row[3],blob))
        return ledger.issue_locked(owner,240_000_000_000)


def fresh(screen,now,sha,run):
    require(screen["contract"]==contract(sha,run) and
            0<=now-screen["end"][0]<240_000_000_000,
            "expired or unrelated calibration")
