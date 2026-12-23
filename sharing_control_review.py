"""Independently replay actor generations, durable writes and Prometheus evidence."""
import json
from pathlib import Path
import sys

from alarm_review import require,same
from cut_review import fingerprint
from sharing_authority import receipt,scope
from sharing_watch_review import audit


def verify_book(book,key):
    pids = book["pids"]
    require(len(book["host"])==64 and set(pids)=={"primary","backup"} and all(type(v)==int and v>0 for v in pids.values())
            and len(set(pids.values()))==2,"controller identity")
    require(same(book["transition"],dict(index=26,exit=75,reader=9,phase="veto",generation=2))
            and book["sources"]==["primary"]*26+["backup"]*4,"wrong takeover")
    state = dict(scope=scope(key),generation=0,owner=None,sequence=0,ticket=None,
                 reader=None,phase="screening",decision=None)
    rows = iter(book["trail"])
    last = 0

    def match(action,**updates):
        nonlocal last
        state.update(updates)
        item = next(rows,None)
        require(item and type(item["at"])==int and item["at"]>last
                and item["action"]==action and same(state,item["state"]),"unexpected transition "+action)
        last = item["at"]

    match("provision")
    lease = dict(generation=1,owner="primary")
    match("claim",**lease)
    for i in range(1,10):
        ticket = dict(lease=lease,scope=fingerprint(scope(key)),sequence=i)
        match("issue",ticket=ticket,sequence=i,reader=i)
        match("accept",ticket=None)
        if i==9:
            match("begin",phase="pending")
            match("finish",phase="veto",decision=receipt(key))
            match("claim",generation=2,owner="backup")
        match("retire",reader=None)
    require(next(rows,None) is None and same(book["final"],state),"unexpected reader after veto")
    return state["decision"]


def verify(watch,rev,key):
    metrics = audit(watch,rev,key,with_veto=True)
    decision = verify_book(watch["authority"],key)
    return dict(metrics=metrics,review=decision,revision=rev,run=key,source=fingerprint(watch),release=False)


if __name__=="__main__":
    rev,key = sys.argv[1:]
    result = verify(json.loads(Path("watch.json").read_bytes()),rev,key)
    print(json.dumps(result,sort_keys=True))
    Path("decision.json").write_text(json.dumps(result,separators=(",",":")))
