"""Check each dashboard value by policy and stage, including outages."""
from hashlib import sha256
import json
from pathlib import Path
from handoff_metrics import FIELDS,CONFIRMED_FIELDS,metrics,snapshot
from slot_review import need


def verify(trace,original):
    extended = "quiet/shared" in original
    missing = "flush/adaptive" if extended else "standby"
    extra = "writer/shared" if extended else "writer"
    expected = [("normal",[]),("missing",[["HandoffReceiptMissing",""]]),
                ("extra",[["HandoffBillingMismatch",extra]]),
                ("down",[["HandoffScrapeDown",""]]),("restored",[])]
    if extended:
        expected.insert(3,("unconfirmed",[["HandoffProofMismatch","transport/dedicated"]]))
    need(len(trace)==len(expected),"stage count")
    for frame,(stage,alerts) in zip(trace,expected):
        need(frame["name"]==stage and frame["alerts"]==alerts and frame["up"]==[int(stage!="down")],
             "observation or alert")
        reference = {str(i):{m:values[f] for m,values in original.items()} if stage!="down" else {}
                     for i,f in enumerate(CONFIRMED_FIELDS if extended else FIELDS,1)}
        if stage=="missing":
            del reference["5"][missing]
        if stage=="extra":
            reference["6"][extra] += 1
        if stage=="unconfirmed":
            reference["12"]["transport/dedicated"] -= 1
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
    trace = json.loads(Path("handoff-trace.json").read_bytes())
    actual = json.loads(Path("delivery-metrics.json").read_bytes())
    reference = snapshot("quiet/shared" in actual)
    need(actual==reference,"source mismatch")
    print(verify(trace,reference))
