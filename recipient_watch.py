"""Read work-order states from audited checkpoints, keeping disputes separate from postings."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

from recipient_review import audit
from slot_review import need

FIRST = ("51402104587","91af455db4f211c1918471d6802d168e30f0b05f",
         "db390d2799aac82fb6a5526a9f01a872bddf1cf11e83e8700c49b96d665ea898")
FIELDS = ("orders","unknown","unavailable","review","authorized","cancelled",
          "reissued","delivered","posted","disputes","fenced","waiting")
STAGES = ("open","blind","missing","repeat_attempt","known","review","recovered",
          "extra_charge","late","conflict","down","restored")


WATCH = ("51403272748","8420e1461b6414518027528019d397edf5b4922f",
         "e419de203f722db364af3d76db47babd9153343c36fe28ec91f795346e6ddb36")


def archive(record=WATCH):
    run,commit,digest = record
    raw = Path(__file__).with_name("examples").joinpath("recipient-watch-"+run+".json").read_bytes()
    need(sha256(raw).hexdigest()==digest,"changed monitor archive")
    data = json.loads(raw)
    expected = metrics(data["recipient-flow"],commit,run)
    need(expected==data["delivery-metrics"],"source changed")
    return data,verify(data["handoff-trace"])


def replay():
    run,commit,digest = FIRST
    raw = Path(__file__).with_name("examples").joinpath("recipient-flow-"+run+".json").read_bytes()
    need(sha256(raw).hexdigest()==digest,"changed baseline")
    return audit(json.loads(raw),commit,run)


def metrics(trace,commit,run):
    audit(trace,commit,run)
    frames = {}
    for phase in ("open","blind","known","review","recovered","late","conflict"):
        r = trace[phase]
        state = r["state"]
        seen = state["phases"]
        phases = [s[2] for s in seen]
        grants = sum(row[2]=="retry" for row in state["reviews"])
        counts = [len(trace["orders"]),phases.count("unknown"),
                  sum(p["status"]=="no_reply" for p in r.get("probes",[])),
                  phases.count("absent"),grants,phases.count("cancelled"),
                  sum(row[1]==2 and row[2]!="ready" for row in seen),
                  sum(row[2] in ("posted","dispute") and row[3] is not None for row in seen),
                  len(state["units"]),phases.count("dispute"),
                  sum(row[-1] is not None for row in state["grants"]),
                  sum(row[2]=="approved" and not any(p[0]==row[0] and p[1]==2 and p[2]!="ready"
                      for p in seen) for row in seen)]
        frames[phase] = dict(zip(("w_"+k for k in FIELDS),counts))
    return frames


def verify(trace):
    need(tuple(r["name"] for r in trace)==STAGES,"missing observation")
    # Independent reference in dashboard order, with explicit fault injections.
    counts = [
        [6,6,0,0,0,0,0,0,0,0,0,0],
        [6,6,6,0,0,0,0,0,0,0,1,0],
        [6,6,None,0,0,0,0,0,0,0,1,0],
        [6,6,6,0,0,0,1,0,0,0,1,0],
        [6,0,0,2,0,0,0,4,4,0,1,0],
        [6,0,0,0,1,1,0,4,4,0,1,1],
        [6,0,0,0,1,1,1,5,5,0,2,0],
        [6,0,0,0,1,1,1,5,6,0,2,0],
        [6,0,0,0,1,1,1,5,5,0,2,0],
        [6,0,0,0,1,1,1,5,5,1,2,0],
        [None]*12,
        [6,0,0,0,1,1,1,5,5,1,2,0],
    ]
    alarms = [["Pending"],["Pending"],["HandoffReceiptMissing","Pending"],["Pending","Retry"],
              ["Review"],[],[],["Billing"],[],["Dispute"],["HandoffScrapeDown"],["Dispute"]]
    totals = []
    for frame,values,names in zip(trace,counts,alarms):
        checks = [[n,""] if n.startswith("Handoff") else ["WorkOrder"+n,"desk"] for n in names]
        panels = {str(i):{} if n is None else {"desk":n} for i,n in enumerate(values,1)}
        need(frame["up"]==[int(frame["name"]!="down")] and frame["alerts"]==checks
             and frame["panels"]==panels,"incorrect observations at "+frame["name"])
        totals.append(sum(len(p) for p in panels.values()))
    return totals


if __name__=="__main__":
    report = json.loads(Path("recipient-flow.json").read_bytes())
    frame = metrics(report,os.environ["GITHUB_SHA"],os.environ["GITHUB_RUN_ID"])
    path = Path("delivery-metrics.json")
    if sys.argv[1:]==["verify"]:
        need(frame==json.loads(path.read_bytes()),"wrong panel data")
        print(verify(json.loads(Path("handoff-trace.json").read_bytes())))
    else:
        path.write_text(json.dumps(frame,sort_keys=True)+"\n")
