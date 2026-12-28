"""Reproduce stale acceptance, then resolve a closed training bill on another host."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from alarm_review import require
from closed_book import digest,export_closed,files,lookup,rebuild,store,trusted
from cut_review import boot,issue
from fork_journal import acknowledge,backup,commit,head,inspect,promote,provision
from journal_rewind import raw_state,refuse
from meter_service import canonical


def delivery_message(order,row):
    """Encode one audited delivery in the closed-order lab's message format."""
    run = order["order"]["run"]
    line,epoch = row["line"],row["epoch"]
    require(line["run"]==run,"unrelated sender line")
    name = digest([run,line["reverses"] or line["event"]])[:32]
    credit = line["units"]<0
    step_digest = order["steps"][line["step"]-1][3]
    if epoch==1 and line["step"]==3:
        step_digest = order["inflight"]["attempt"]["digest"]
    return dict(line,name=name,lease_id=digest([run,line["owner"],epoch])[:32],
                event=("credit-" if credit else "charge-")+name,
                reverses="charge-"+name if credit else "",compute=epoch,
                storage=1,digest=step_digest)


def capture(order,root):
    run = order["order"]["run"]
    book,writer = (digest([kind,run])[:32] for kind in ("book","writer"))
    (root/"live").mkdir()
    (root/"baseline").mkdir()
    ref = provision(*files(store(root/"live")),book)
    legacy = store(root/"baseline")
    anchor = head([])
    promote(ref,book,writer,0,anchor,anchor)
    for n,row in enumerate(order["order"]["meter"],1):
        message = delivery_message(order,row)
        anchor = commit(ref,book,writer,1,anchor,message)["head"]
        acknowledge(ref,book,writer,1,anchor)
        if n==4:
            early = anchor
            for src,dst in zip(files(ref),files(legacy)):
                backup(src,dst)
            export_closed(ref,root/"stale",book)
    rows = inspect(ref,book)
    accepted = dict(book=book,writer=writer,history=rows,head=anchor)
    repeated = commit(legacy,book,writer,1,early,rows[4][2])
    net = sum(msg["units"] for _,_,msg,status in inspect(legacy,book) if status=="inserted")
    return dict(order=order,accepted=accepted,
                counterexample=dict(prior=early,result=repeated["tail"][0][-1],net=net))


def recover(root,pin,rev,key,host):
    source = root/"cut.json"
    doc = trusted(source,pin,rev,key)
    book,writer = doc["book"],doc["writer"]
    queries = [r[2] for r in doc["history"][4:]]
    msg = queries[0]
    stale = store(root/"stale")

    def state(ref):
        raw = raw_state(ref,book)
        require(raw["generation"]==[(1,writer)],"wrong authority")
        for field in ("witness","sender"):
            require(len(raw[field])==1 and raw[field][0][:3]==(book,1,writer),"wrong book")
        return dict(head=raw["history"],progress=list(raw["witness"][0][3:]),
                    sender=list(raw["sender"][0][3:]))

    def unavailable(path,ref):
        moved = path.with_suffix(".away")
        path.rename(moved)
        try:
            return refuse(lookup,ref,source,pin,rev,key,msg)
        finally:
            moved.rename(path)

    before = state(stale)
    denied = dict(missing=refuse(lookup,stale,root/"missing",pin,rev,key,msg),
                  mismatched=refuse(lookup,stale,source,"0"*64,rev,key,msg),
                  scope=refuse(lookup,stale,source,pin,rev,key+"-wrong",msg),
                  rollback=refuse(lookup,stale,source,pin,rev,key,msg))
    fresh = rebuild(root/"recovered",source,pin,rev,key)
    restored = state(fresh)
    for prefix,ref,anchor in (("old",stale,before["head"]),("new",fresh,restored["head"])):
        denied[prefix+"_promote"] = refuse(promote,ref,book,"0"*32,1,anchor,anchor)
        denied[prefix+"_commit"] = refuse(commit,ref,book,writer,1,anchor,msg)
    answers = [lookup(fresh,source,pin,rev,key,q) for q in queries]
    denied.update(conflict=refuse(lookup,fresh,source,pin,rev,key,dict(msg,digest="0"*64)),
                  lost_after_read=unavailable(source,fresh),
                  missing_file=unavailable(fresh.sender,fresh))
    return dict(host=host,rev=rev,key=key,pin=pin,before=before,after=state(stale),
                restored=restored,again=state(fresh),answers=answers,rejections=denied)


if __name__=="__main__":
    phase,rev,key = sys.argv[1:]
    if phase=="capture":
        with TemporaryDirectory(dir=".") as folder:
            root = Path(folder)
            packet = capture(json.loads(Path("order.json").read_bytes()),root)
            (root/"stale").rename("stale")
            Path("packet.json").write_text(canonical(packet))
    elif phase=="issue":
        doc = issue(json.loads(Path("packet.json").read_bytes()),rev,key,boot())
        Path("cut.json").write_text(canonical(doc))
        with open(os.environ["GITHUB_OUTPUT"],"a") as out:
            print("pin="+digest(doc),file=out)
    elif phase=="recover":
        result = recover(Path.cwd(),os.environ["PIN"],rev,key,boot())
        Path("result.json").write_text(canonical(result))
    else:
        raise ValueError(phase)
