"""Independent checks of volume history, container replacement and dispute isolation."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from restart_review import audit as training, require, same


def head(*books):
    rows = []
    for book in books:
        events = {msg["event"]:msg for msg in book["events"]}
        for key,outcome in book["visits"]:
            e = events[key]
            body = json.dumps(e,sort_keys=True,separators=(",",":"))
            rows.append([e["run"],key,outcome,body])
    return [len(rows),sha256(json.dumps(rows,separators=(",",":")).encode()).hexdigest()]


def audit(data,commit,run):
    summary = training(data,commit,run)
    report = data["handover"]
    main = data["receiver"]
    empty = dict(events=[],visits=[])
    partial = dict(events=main["events"][:5],visits=main["visits"][:7])
    anchor = head(dict(events=main["events"][:4],visits=main["visits"][:6]))
    copies = [dict(e,run=run+"-probe") for e in main["events"]]
    probe = dict(events=copies,visits=[[e["event"],"inserted"] for e in copies])
    damaged = dict(events=copies,visits=probe["visits"]+[[copies[0]["event"],"conflict"]])
    boundary = head(main,probe)
    volume = report["volume"]
    nodes = report["nodes"]
    require(re.fullmatch("[a-f0-9]{32}",volume) and len(nodes)==5,"volume")
    seen = set()
    expected = [(None,empty,empty),(anchor,partial,empty),(boundary,main,probe),
                (boundary,main,probe),(boundary,main,damaged)]
    for index,(node,(prefix,a,b)) in enumerate(zip(nodes,expected),1):
        ident = node["container"]
        require(re.fullmatch("[a-f0-9]{64}",ident) and ident not in seen,"container reuse")
        seen.add(ident)
        binding = dict(ready=True,volume=volume,epoch=index,head=head(a,b))
        require(same(node,dict(point="started",container=ident,mount=["volume","usage-book",True],
                               anchor=prefix,binding=binding,main=a,probe=b,port=8127)),
                "missing history or wrong authority")
    exits = [dict(point=point,event=event,epoch=epoch,code=137,oom=False) for point,event,epoch in (
        ("credit-committed",partial["events"][-1]["event"],1),
        ("conflict-in-tx",copies[0]["event"],2),("conflict-committed",copies[0]["event"],4))]
    require(same(report["exits"],exits) and same(report["disconnects"],[[0,None]]*2),"wrong fault")
    require(same(report["stale"],[[503,{"ready":False}]]*3),"obsolete reader or writer")
    require(report["statuses"]==["matched","matched","disputed"] and same(report["receiver"],main)
            and same(report["final"],main) and same(report["dispute"],damaged),"lost or leaked conflict")
    return dict(**summary,meter_generations=5,meter_crashes=3,stale_denials=3,probe="disputed")


if __name__=="__main__":
    print(json.dumps(audit(json.loads(Path("volume.json").read_bytes()),*sys.argv[1:])))
