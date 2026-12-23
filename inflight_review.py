"""Read one complete Ray/Prometheus/Grafana drill without importing the worker runtime."""
import json
from pathlib import Path
import sys

from alarm_review import require,same
from lease_ledger import SCOPE
from outage_review import audit as inspect_outage


def audit(data,revision,run):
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
    clocks = [data["interruption"]["fault"]["end"],row["locked"],first["start"],first["durable"],
              first["observed"],task["start"],row["ready"],data["primary_checks"][1]["due"],
              data["alarms"][1][5],row["unlock"],task["finish"],second["start"],second["durable"],
              second["observed"],events[1]["at"],events[2]["at"],data["states"][2]["at"],
              data["admitted_ns"],events[3]["at"],row["reviewed"],events[4]["at"],events[5]["at"],
              data["canary"][0]["committed_at"]]
    require(all(type(t) is int and t>0 for t in clocks) and
            all(a<b for a,b in zip(clocks,clocks[1:])),"missing takeover overlap")
    concurrent = [a for a in data["api"] if task["start"]<=a[2]<=a[6]<=row["unlock"]]
    require(concurrent and report["training_units"]==4 and report["billing"]==
            ["pending","pending","matched","matched"],"service interrupted or unsettled")
    return dict(report,lock_ns=row["unlock"]-row["locked"],stale_wait_ns=task["finish"]-task["start"],
                projection_gap_ns=second["durable"]-first["durable"],concurrent=len(concurrent),
                controllers=2,projected_once=True,release=False)


if __name__=="__main__":
    result = audit(json.loads(Path(sys.argv[1]).read_bytes()),sys.argv[2],sys.argv[3])
    print(json.dumps(result,sort_keys=True))
    if not result["alarm_budget_met"]:
        raise SystemExit("alarm deadline missed")
