"""Check each dashboard value by policy and stage, including outages."""
from hashlib import sha256
import json
from pathlib import Path
from handoff_metrics import FIELDS,metrics
from slot_review import need


def verify(trace,original):
    expected = [("normal",[]),("missing",[["HandoffReceiptMissing",""]]),
                ("extra",[["HandoffBillingMismatch","writer"]]),
                ("down",[["HandoffScrapeDown",""]]),("restored",[])]
    need(len(trace)==len(expected),"stage count")
    for frame,(stage,alerts) in zip(trace,expected):
        need(frame["name"]==stage and frame["alerts"]==alerts and frame["up"]==[int(stage!="down")],
             "observation or alert")
        reference = {str(i):{m:values[f] for m,values in original.items()} if stage!="down" else {}
                     for i,f in enumerate(FIELDS,1)}
        if stage=="missing":
            del reference["5"]["standby"]
        if stage=="extra":
            reference["6"]["writer"] += 1
        need(frame["panels"]==reference,"panel totals")
    return [sum(map(len,t["panels"].values())) for t in trace]


def archived():
    from handoff_archive import paired
    raw = Path(__file__).with_name("examples").joinpath("handoff-watch-51379854475.json").read_bytes()
    need(sha256(raw).hexdigest()=="44736921a5a5d17f5d35ecbc1af548dd37f756e9cd9fe0fd6e2b59d1a2de01b3",
         "monitor archive changed")
    data = json.loads(raw)
    _,a,_,b,report = paired()
    reference = metrics(a,b,report)
    need(data["run"]=="51379854475" and data["commit"]=="52542a8c5d5ab0961684dc194fd31e1af7216e1d"
         and data["metrics"]==reference,"wrong observation input")
    return data,verify(data["trace"],reference)


if __name__=="__main__":
    from handoff_archive import paired
    _,a,_,b,data = paired()
    print(verify(json.loads(Path("handoff-trace.json").read_bytes()),metrics(a,b,data)))
