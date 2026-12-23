"""Replay an unfinished bill from a real CPU trace in a fresh, isolated recipient."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Barrier

from alarm_review import require,same
from closed_book import digest,files,store
from cut_evidence import ARCHIVE,PIN
from cut_review import reconstruct
from fork_journal import backup,commit,head,promote
from journal_rewind import raw_state,refuse
from meter_volume import Fenced
from receipt_authority import current,freeze,initialize,post,projection,sync,transfer


def inputs():
    archived = json.loads(ARCHIVE.read_bytes())
    require(digest(archived)==PIN,"changed seed order")
    bill,_ = reconstruct(archived["packet"]["order"],archived["rev"],archived["key"])
    # Distinct namespace for the new trial. No archive file is attached as a ledger.
    book,a,b = [digest([role,bill["book"]])[:32] for role in ("live-test","old","replacement")]
    return book,a,b,[row[2] for row in bill["history"][:6]]


def lost(response):
    require(response["receipt"]["position"]==5,"wrong crash point")
    os._exit(43)


def original(root,point):
    book,a,_,events = inputs()
    receiver = root/"recipient.db"
    ref = store(root/"active")
    grant = current(receiver,book)[0]
    require(grant["writer"]==a and grant["head"]==head([]),"dirty start")
    for message in events[:4]:
        grant = sync(ref,receiver,grant,message)["state"]
    for f,dst in zip(files(ref),files(store(root/"old"))):
        backup(f,dst)
    if point=="before":
        sync(ref,receiver,grant,events[4],before_commit=lambda: os._exit(41))
    elif point=="after":
        sync(ref,receiver,grant,events[4],after=lost)
    raise RuntimeError("expected exit")


def execute(root,point):
    count,code = {"before":(4,41),"after":(5,43)}[point]
    book,a,b,events = inputs()
    receiver = root/"recipient.db"
    initialize(receiver,book,a,events)
    for name in ("active","old"):
        (root/name).mkdir()
    ref = store(root/"active")
    projection(ref,book)
    proc = subprocess.run([sys.executable,"-B",str(Path(__file__).resolve()),str(root),point],timeout=15)
    require(proc.returncode==code,"unexpected worker exit")
    initial = raw_state(ref,book)
    state,rows = current(receiver,book)
    before = state["head"]
    old = store(root/"old")
    require(raw_state(old,book)==initial and before[0]==count and
            initial["history"]==head(rows[:4]),"wrong lost response boundary")
    expired = dict(state,head=initial["history"])
    held = freeze(receiver,state)
    denied = dict(stale=refuse(sync,old,receiver,expired,events[4]),
                  promotion=refuse(promote,old,book,b,1,initial["history"],initial["history"]),
                  local=refuse(commit,old,book,a,1,initial["history"],events[4]),
                  bypass=refuse(commit,receiver,book,a,1,before,events[5]))
    denied["held"] = refuse(post,receiver,state,before,events[5])
    # The controller observes a real process exit. The two business approvals are lab fixtures.
    approval = dict(scope=digest([held,b]),exit_observed=proc.returncode==code,
                    operations=True,billing=True,reconciled=before)
    for name in ("exit_observed","operations","billing"):
        denied[name] = refuse(transfer,receiver,held,b,dict(approval,**{name:False}))
    denied["wrong_receipt"] = refuse(transfer,receiver,held,b,dict(approval,reconciled=head(rows[:3])))
    issued = grant = transfer(receiver,held,b,approval)
    denied["reused"] = refuse(transfer,receiver,held,b,approval)
    denied["former"] = refuse(post,receiver,state,before,events[5])
    denied["unresolved"] = refuse(sync,old,receiver,grant,events[5])
    moved = root/"absent"
    receiver.rename(moved)
    try:
        denied["offline"] = refuse(sync,old,receiver,grant)
        require(not receiver.exists(),"accidental reinitialization")
    finally:
        moved.rename(receiver)
    require(raw_state(old,book)==initial,"failed requests rewrote state")
    caught = sync(old,receiver,grant,events[4])
    denied["different"] = refuse(sync,old,receiver,caught["state"],dict(events[4],storage=2))

    grant = caught["state"]
    # Both copies submit the same reversal with the same epoch and confirmed position.
    sync(ref,receiver,grant)
    barrier = Barrier(2,timeout=4)
    def deliver(target):
        barrier.wait()
        try:
            return sync(target,receiver,grant,events[5])["receipt"]
        except Fenced as exc:
            return str(exc)
    with ThreadPoolExecutor(2) as pool:
        race = list(pool.map(deliver,[ref,old]))
    last,rows = current(receiver,book)
    retried = [sync(target,receiver,last,events[5])["receipt"] for target in (ref,old)]
    final = [raw_state(target,book) for target in (ref,old)]
    return dict(exit_code=proc.returncode,old=initial,lost=state,held=held,grant=issued,
                rejections=denied,recovered=caught,concurrent=race,again=retried,
                projections=final,recipient=rows,state=last)


def trial():
    result = {}
    for point in ("before","after"):
        with TemporaryDirectory() as tmp:
            result[point] = execute(Path(tmp),point)
    return result


if __name__=="__main__":
    if len(sys.argv)==3:
        original(Path(sys.argv[1]),sys.argv[2])
    else:
        result = trial()
        Path("restart.json").write_text(json.dumps(result,sort_keys=True))
