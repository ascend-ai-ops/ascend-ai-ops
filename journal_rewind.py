"""Run three independent lab processes against the same three mounted stores."""
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sys

from fork_journal import (Witnessed,acknowledge,backup,commit,create,head,inspect,
                          open_existing,promote,provision,read)
from fork_review import audit
from meter_volume import Fenced


def inputs():
    raw = Path(__file__).with_name("examples").joinpath("fork-51300143809.json").read_bytes()
    if sha256(raw).hexdigest()!="2ef6b5ba9e0c5d4f4d547e0de526683cbf2fba917d68114f6a15c8aca89b6dc0":
        raise ValueError("unrecognized source")
    data = json.loads(raw)
    audit(data,"a43364312cb30f98f633d51664ac8fc8de04fc19","51300143809")
    original = {m["event"]:m for m,_ in data["outbox"]}
    return data["fork"]["book"],data["fork"]["writers"],[
        [original[key],status] for key,status in data["receiver"]["visits"]]


def raw_state(store,book):
    with closing(open_existing(store.journal)) as db:
        history = head(read(db,book))
        generation = db.execute("SELECT epoch,writer FROM grant_state").fetchall()
    with closing(open_existing(store.witness)) as db:
        witness = db.execute("SELECT * FROM confirmed").fetchall()
    with closing(open_existing(store.sender)) as db:
        sender = db.execute("SELECT * FROM ack").fetchall()
    return dict(history=history,generation=generation,witness=witness,sender=sender)


def refuse(action,*args):
    try:
        action(*args)
    except Fenced as err:
        return str(err)
    raise ValueError("unsafe acceptance")


def scenario(phase,root):
    j,x,s = (Path(root)/folder for folder in ("history","external","sender"))
    book,(a,b),visits = inputs()
    store = Witnessed(j/"live",x/"progress",s/"ack")
    old = j/"legacy"
    anchors = [head([[1,a,*r] for r in visits[:n]]) for n in range(len(visits)+1)]
    early,complete = anchors[12],anchors[-1]
    retry = visits[12][0]
    if phase=="record":
        provision(store.journal,store.witness,store.sender,book)
        create(old,book,primary=True)
        for target in (store,old):
            promote(target,book,a,0,anchors[0],anchors[0])
        statuses = []
        for i,(msg,status) in enumerate(visits):
            for target in (store,old):
                receipt = commit(target,book,a,1,anchors[i],msg)
                if receipt["tail"]!=[[1,a,msg,status]]:
                    raise ValueError("sender and journal diverged")
                if target==store:
                    acknowledge(store,book,a,1,receipt["head"])
                    statuses.append(receipt["tail"][0][-1])
            if i==11:
                backup(store.journal,j/"early")
                backup(store.witness,x/"early")
                backup(old,j/"old")
        backup(store.journal,s/"confirmed")
        backup(store.witness,s/"proof")
        return dict(statuses=statuses,state=raw_state(store,book))
    if phase=="rollback":
        backup(j/"old",old)
        promote(old,book,b,1,early,early)
        baseline = commit(old,book,b,2,early,retry)["tail"][0]
        backup(j/"early",store.journal)
        cases = []
        for dual in (False,True):
            if dual:
                backup(x/"early",store.witness)
            before = raw_state(store,book)
            refused = [refuse(action,*args) for action,args in (
                (promote,(store,book,b,1,early,early)),(commit,(store,book,a,1,early,retry)),
                (commit,(store,book,a,1,early)),(inspect,(store,book)),
                (promote,(store.journal,book,b,1,early,early)))]
            cases.append(dict(before=before,reasons=refused,after=raw_state(store,book)))
        return dict(baseline=baseline,cases=cases)
    if phase=="restore":
        # Explicit operator action in the lab only. Never reset an unverified ledger to blank.
        backup(s/"confirmed",store.journal)
        backup(s/"proof",store.witness)
        restored = inspect(store,book)
        if head(restored)!=complete:
            raise Fenced("restored records differ")
        promote(store,book,b,1,complete,early)
        stale = refuse(commit,store,book,a,1,complete,retry)
        final = commit(store,book,b,2,complete,retry)
        acknowledge(store,book,b,2,final["head"])
        return dict(stale=stale,history=inspect(store,book),state=raw_state(store,book))
    raise ValueError("unknown phase")


if __name__=="__main__":
    print(json.dumps(scenario(sys.argv[1],"/"),sort_keys=True))
