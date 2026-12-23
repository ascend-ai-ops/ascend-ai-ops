"""Counterfactual settlement in two isolated books. No payments or production writes."""
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from uuid import uuid4
from time import monotonic_ns

MODES = ("published","verified")
FIELDS = ("model","version","adam","rng")


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False)


def manifest(report,receiver,root):
    live = [r for r in report["records"] if r[7]=="live"]
    lines = []
    for step,owner,epoch,obj in report["steps"]:
        row, = [r for r in live if r[5]==step]
        name,lease,holder,compute,storage,_,digest,*_ = row
        event, = [e for e in receiver["events"] if e["event"]=="charge-"+name]
        keys = "tenant order run step owner compute storage digest lease_id units".split()
        if ([event[k] for k in keys]!=["blue","train-1",report["run"],step,owner,epoch,storage,obj,lease,1]
                or [holder,compute,digest]!=[owner,epoch,obj]
                or any(e["reverses"]==event["event"] for e in receiver["events"])):
            raise ValueError("unbacked publication")
        body = (root/f"{step}.pt").read_bytes()
        if not 0<len(body)<=8388608 or sha256(body).hexdigest()!=obj:
            raise ValueError("source changed")
        lines.append(dict(event,size=len(body)))
    if [line["step"] for line in lines]!=[1,2,3] or len(live)!=3 or receiver!=report["inbox"]:
        raise ValueError("scope")
    return lines


def consistent(line,order,proof):
    if not order or not proof:
        return False
    obj,size,step = line["digest"],line["size"],line["step"]
    tag = line["name"]
    stored = dict(tracking=tag,size=size,object=obj)
    if canonical(order)!=canonical(dict(seq=step,tracking=tag,size=size,expected=obj,stored=stored)):
        return False
    checks = {k:True for k in FIELDS}
    return (canonical([proof.get(k) for k in ("step","file","size")])==canonical([step,obj,size])
            and canonical(proof.get("fields"))==canonical(checks)
            and canonical(proof.get("next_state"))==canonical(checks)
            and isinstance(proof.get("reference"),dict)
            and proof["reference"].get("version")==step+1
            and proof["reference"].get("exact_matches")==32
            and canonical(proof["reference"])==canonical(proof.get("restored")))


def initialize(path,lines):
    Path(path).touch(exist_ok=False)
    with closing(sqlite3.connect(path)) as db,db:
        db.executescript("""
            CREATE TABLE contract(singleton INTEGER PRIMARY KEY CHECK(singleton=1),body TEXT);
            CREATE TABLE posted(mode TEXT,event TEXT,seq INTEGER,PRIMARY KEY(mode,event));
            CREATE TABLE reviews(stage INTEGER PRIMARY KEY, challenge TEXT UNIQUE NOT NULL);
            CREATE TABLE snapshots(stage INTEGER PRIMARY KEY,body TEXT);
        """)
        db.execute("INSERT INTO contract VALUES(1,?)",(canonical(lines),))


def request_review(path,stage):
    if type(stage)!=int or stage<1:
        raise ValueError("unknown stage")
    with closing(sqlite3.connect(Path(path).resolve().as_uri()+"?mode=rw",uri=True)) as db,db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT COALESCE(MAX(stage),0) FROM snapshots").fetchone()!=(stage-1,):
            raise ValueError("review out of sequence")
        db.execute("INSERT OR IGNORE INTO reviews VALUES(?,?)",(stage,uuid4().hex))
        return db.execute("SELECT challenge FROM reviews WHERE stage=?",(stage,)).fetchone()[0]


def binding(line,challenge):
    keys = ("tenant","order","run","lease_id","event","compute","storage","step","digest")
    return dict(challenge=challenge,**{k:line[k] for k in keys})


def close_stage(path,lines,stage,orders,proofs):
    """Accept increasing stages or an exact replay. Conflicts do not create negative units."""
    if type(stage)!=int or stage<1:
        raise ValueError("bad stage")
    for rows,key in ((orders,"seq"),(proofs,"step")):
        ids = [r[key] for r in rows]
        if ids and canonical(ids)!=canonical([1,2,3]):
            raise ValueError("scope or duplicate")
    with closing(sqlite3.connect(Path(path).resolve().as_uri()+"?mode=rw",uri=True)) as db,db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT body FROM contract").fetchone()!=(canonical(lines),):
            raise ValueError("terms changed")
        issued = db.execute("SELECT challenge FROM reviews WHERE stage=?",(stage,)).fetchone()
        if proofs or issued:
            if not issued or len(proofs)!=len(lines) or any(
                    canonical(p.get("binding"))!=canonical(binding(line,issued[0]))
                    for line,p in zip(lines,proofs)):
                raise ValueError("unbound, foreign or replayed recovery evidence")
        last = db.execute("SELECT stage,body FROM snapshots ORDER BY stage DESC LIMIT 1").fetchone()
        payload = canonical([orders,proofs])
        if last!=(stage,payload):
            if stage!=(last[0]+1 if last else 1):
                raise ValueError("stale or conflicting adjudication")
            db.execute("INSERT INTO snapshots VALUES(?,?)",(stage,payload))
        result = {}
        for mode in MODES:
            added,held,disputed = [],[],[]
            for i,line in enumerate(lines):
                event = line["event"]
                exists = db.execute("SELECT 1 FROM posted WHERE mode=? AND event=?",(mode,event)).fetchone()
                eligible = mode=="published" or consistent(line,orders[i] if orders else None,
                                                           proofs[i] if proofs else None)
                if not eligible:
                    (disputed if exists else held).append(event)
                elif not exists:
                    db.execute("INSERT INTO posted VALUES(?,?,?)",(mode,event,i+1))
                    added.append(event)
            posted = [x for x, in db.execute("SELECT event FROM posted WHERE mode=? ORDER BY seq",(mode,))]
            result[mode] = dict(added=added,posted=posted,held=held,disputed=disputed)
    return dict(stage=stage,at=monotonic_ns(),books=result)
