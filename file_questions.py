"""Can a shadow judge identify a billable attempt after lost acknowledgements?"""
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from checkpoint_lab import evaluate, investigate
from file_review import audit
from file_trial import Catalog, Grant, SCOPE, drive, visible
from observability.paths import decode
from path_replay import ARCHIVE, recorded

SOURCE = "b42bdad56a7a603ed2b16725694804a82de34441"
RUN = "51290141887"
INITIAL = ("digest",)
KNOWN = INITIAL+("owner","synced","ack","compute_epoch")


def record(name,owner,epoch,storage,digest,labels,receipt,objects):
    # Receipt observations omit the object identity. Fresh reader supplies the label.
    return dict(observations=dict(digest=digest==receipt[3],owner=owner==receipt[0],
                                  compute_epoch=epoch==receipt[1],storage_epoch=storage==receipt[2],
                                  synced="synced" in labels,ack="published duplicate" in labels),
                resumed=name in objects,expected=True)


def development():
    raw = Path(__file__).with_name("examples").joinpath(f"file-report-{RUN}.json").read_bytes()
    if sha256(raw).hexdigest()!="c59ffd14569e2f09ad67ff5e4bbb271d1f90db66714917758df70d3617f6c613":
        raise ValueError("bad development sample")
    data = json.loads(raw)
    audit(data,SOURCE,RUN)
    objects = {entry[3] for entry in data["rows"][-1]["visible"]}
    samples = []
    for r in data["rows"]:
        _,owner,epoch,digest = data["steps"][r["step"]-1]
        # In the first trial both authorities advanced in lockstep.
        samples.append(record(r["name"],r["owner"],r["epoch"],r["epoch"],r["digest"],
                              [x for x,_ in r["events"]],(owner,epoch,epoch,digest),objects))
    return samples


def probe(advance):
    # Two publishers die without an ACK. Only the second got into the catalog.
    list(recorded())
    _,items = decode(json.loads(Path(__file__).with_name("examples").joinpath(
        ARCHIVE).read_bytes())["events"][1]["rows"])
    with TemporaryDirectory() as home, closing(Catalog(home)) as c:
        c.init()
        c.pool.publish(1,items)
        samples = []
        for version,case in ((1,"kill-synced"),(3,"kill-indexed")):
            g = Grant("same",c.ledger.issue("same",60_000_000_000),
                      c.pool.reserve(*SCOPE,version,1),version,1)
            payload = b"same synthetic update"
            name = c.stage(g,1,payload)
            trace = drive(c,case,g,name,payload)
            samples.append((name,g.owner,c.desk.current(SCOPE)[2],version,
                            sha256(payload).hexdigest(),[x for x,_ in trace["events"]]))
            c.reconcile(name)
            c.pool.confirm_drain(SCOPE[1],g.hold)
            c.ledger.close(g.lease,g.owner)
            if version==1:
                c.pool.change(SCOPE[1],1,False)
                c.pool.change(SCOPE[1],2,True)
                if advance:
                    c.desk.change(SCOPE,"v1",mode="manual")
                    c.desk.change(SCOPE,"v1",mode="auto")
        receipt, = c.db.execute("""SELECT l.owner,l.epoch,h.epoch,a.digest FROM attempts a
             JOIN leases l ON a.lease=l.token JOIN holds h ON a.hold=h.token WHERE status='live'""")
        objects = {entry[3] for entry in visible(home)}
        return [record(*args,receipt,objects) for args in samples]


def study():
    rows = development()
    proposal = investigate(rows,INITIAL,KNOWN)
    for q in proposal["challenge"]:
        q["anchor"]="fresh_reader_object"
    if "compute_epoch" not in proposal["candidate"]:
        raise ValueError("unknown intervention")
    # Human-defined intervention for a proposed field: hold the compute epoch
    # constant while issuing a new lease and an independent storage generation.
    changed = probe(True)
    held = probe(False)
    fields = proposal["candidate"]
    gap = investigate(held,fields,KNOWN)
    expanded = investigate(rows+changed+held,fields,KNOWN+("storage_epoch",))
    for q in expanded["challenge"]:
        q["anchor"]="fresh_reader_object"
    return dict(digest=evaluate(rows,INITIAL),ack=evaluate(rows,("ack",)),proposal=proposal,
                changed=evaluate(changed,fields),held=evaluate(held,fields),gap=gap,
                expanded=expanded,release=False)


if __name__=="__main__":
    print(json.dumps(study(),indent=2))
