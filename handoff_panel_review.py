"""Check each dashboard value by policy and stage, including outages."""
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


if __name__=="__main__":
    from handoff_archive import paired
    _,a,_,b,data = paired()
    print(verify(json.loads(Path("handoff-trace.json").read_bytes()),metrics(a,b,data)))
