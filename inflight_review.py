"""Read one complete Ray/Prometheus/Grafana drill without importing the worker runtime."""
import json
from pathlib import Path
import sys

from alarm_review import require,same
from lease_ledger import SCOPE
from outage_review import audit as inspect_outage


def audit(data,revision,run,expected=None,*,meter_trial=False):
    require(meter_trial==("meter_overlap" in data) and
            (not meter_trial or expected=="parallel"),"bind the meter review")
    report = inspect_outage(data,revision,run,stalled=True)
    row = data["inflight"]
    first,second = row["intake"],row["projection"]
    task = row["attempt"]
    require(row["run"]==run and row["scope"]==list(SCOPE) and
            (first["action"],first["status"],second["action"],second["status"])==
            ("accept","held","project","applied"),"scope or controller identity")
    ids = [row["driver"],first["pid"],second["pid"]]
    require(all(type(v) is int and v>0 for v in ids) and len(set(ids))==3 and
            first["exit"]==second["exit"]==42,"missing controller interruption")
    require(task["owner"]==data["owners"][2] and task["step"]==3 and
            task["digest"]==data["steps"][2][3] and task["status"]==data["revoke"]=="denied",
            "old step or replacement mismatch")
    require(row["resend"]==row["replay"]==row["late"]=="duplicate" and
            row["stale_ticket"]=="denied" and same(row["prior"],["v1",1,"auto",1,0]) and
            same(row["projected"],["v1",1,"auto",2,1]) and
            row["record"]==[[*SCOPE,run,"reviewed"]],"replayed authority")
    events = data["order"]["events"]
    fault = data["interruption"]["fault"]["end"]
    primary = data["primary_checks"][1]["due"]
    receipt = data["alarms"][1][5]
    prefix = [fault,row["locked"],first["start"],first["durable"],first["observed"],
              task["start"],row["ready"],primary,receipt]
    business = list(report["alarm_ns"])
    if expected is None:
        require("mode" not in row and "arrival" not in row,"missing mode binding")
    else:
        require(row["mode"]==expected and expected in ("inline","parallel"),"changed observation path")
        tx,arrival = row["reader"],row["arrival"]
        require(tx["owner"]==task["owner"] and tx["row"]==[2,data["steps"][1][3]],"wrong prior read")
        require(tx["ending"]-arrival>=350_000_000 and row["unlock"]-row["ready"]>=450_000_000 and
                tx["ending"]<tx["released"]<row["locked"],"interruption duration")
        prefix = [data["states"][1]["at"],tx["acquired"],fault,arrival,first["start"],
                  first["busy"],tx["ending"],first["durable"],first["observed"],row["locked"],
                  task["start"],row["ready"]]
        if expected=="inline":
            prefix.extend([primary,receipt])
        elif meter_trial:
            # The unrelated writer is injected only after inference, before the receipt.
            require(arrival<primary<data["alarms"][1][4]<tx["ending"] and receipt<row["locked"],
                    "model did not overlap the prior transaction")
        else:
            require(arrival<primary<receipt<tx["ending"],"alarm waited for the project write")
        business[1] = receipt-arrival
    clocks = prefix+[row["unlock"],task["finish"],second["start"],second["durable"],
              second["observed"],events[1]["at"],events[2]["at"],data["states"][2]["at"],
              data["admitted_ns"],events[3]["at"],row["reviewed"],events[4]["at"],events[5]["at"],
              data["canary"][0]["committed_at"]]
    require(all(type(t) is int and t>0 for t in clocks) and
            all(a<b for a,b in zip(clocks,clocks[1:])),"missing takeover overlap")
    concurrent = [a for a in data["api"] if task["start"]<=a[2]<=a[6]<=row["unlock"]]
    require(concurrent and report["training_units"]==4 and report["billing"]==
            ["pending","pending","matched","matched"],"service interrupted or unsettled")
    extra = {}
    if expected:
        missed = 2*sum(t>250_000_000 for t in business)
        extra = dict(method=expected,intake_ns=first["durable"]-arrival,
                     queue_ns=primary-arrival,monitor_only_ns=report["alarm_ns"],
                     alarm_ns=business,restarted_pair_ns=business[1],late=missed,alarm_budget_met=missed==0,all_within_budget=missed==0)
    return dict(report,**extra,lock_ns=row["unlock"]-row["locked"],stale_wait_ns=task["finish"]-task["start"],
                projection_gap_ns=second["durable"]-first["durable"],concurrent=len(concurrent),
                controllers=2,projected_once=True,release=False)


if __name__=="__main__":
    result = audit(json.loads(Path(sys.argv[1]).read_bytes()),sys.argv[2],sys.argv[3],(sys.argv[4] or None) if len(sys.argv)>4 else None)
    print(json.dumps(result,sort_keys=True))
    if result.get("method")=="inline":
        require(result["late"]==2 and result["monitor_only_ns"][1]<250_000_000,
                "did not reproduce the measurement gap")
    elif not result["alarm_budget_met"]:
        raise SystemExit("alarm deadline missed")
