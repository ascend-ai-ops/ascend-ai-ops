"""Offline, fixed-scenario verifier for order-scoped service handover."""
from dataclasses import asdict
import json
from pathlib import Path
import sys
from blackout_review import audit as review_pool
from lease_bill import match_epochs
from tenant_drill import JOB


# Exact archived fixtures only. All new orders require the Ops reviewer roster.
LEGACY_ROSTERS = {
    ("ddd56d3f131496dfea869ee2b0b461217b002cea","51077227292-1"),
    ("a66484e38257374534a1e3fc9632b5517736a1ba","51193326642-1"),
    ("8059a9c5fef3b967e7f3877f6464a743c841ddbe","51272153856-1"),
    ("3277e25ed466b1090d104d611a0f8d66f17c227c","51358527103-1"),
    ("3444a5564e858c624fbd1063a59702b2bc6d2fa6","51359342491-1"),
    ("9d8de83c87122017ece4ead6d0baf69cea7fe8ee","51406401589-1"),
    ("e13eb2a0349d0d9e658e010da506461e7197e067","51407173711-1"),
    ("2cc1aafc2c6408c7a5960b7e0d615b43cb56b067","51408484254-1"),
    ("9133f7a25168e11d67b8eaa142093bdbfea1ab0b","51412976185-1"),
}


def check_business(order, steps, leases, run, *, revision=None):
    scope = [JOB.tenant, JOB.number]
    peer = [JOB.tenant,"west"]
    if order["contract"] != asdict(JOB) or order["run"] != run or not run:
        raise ValueError("wrong order or run")
    expected = [
        ("open",["v1",1,"auto",1,0],["pending"]),
        ("frozen",["v1",1,"auto",2,1],["denied","denied","confirmed"]),
        ("takeover",["v2",1,"manual",3,1],["denied"]),
        ("telemetry_restored",["v2",1,"manual",3,1],["denied"]*3),
        ("reviewed",["v2",1,"manual",4,0],["denied"]*2),
        ("rollback",["v1",1,"auto",5,0],["hold","confirmed","duplicate"]),
        ("resumed",["v1",1,"auto",5,0],["confirmed"])]
    events = order["events"]
    if (len(events) != len(expected) or any(
            (e["name"],e["snapshot"],e["results"]) != spec or e["scope"] != scope
            or type(e["at"]) is not int or (i and events[i-1]["at"] >= e["at"])
            for i,(e,spec) in enumerate(zip(events,expected)))):
        raise ValueError("wrong policy event")
    roles = ("security-duty","security-backup") if (revision,run) in LEGACY_ROSTERS else ("ops-duty","ops-reviewer")
    if (order["incidents"] != [[*scope,"alert",*roles]]
            or order["tickets"] != [[1,*scope,"prior","v1","valve"],
                                     [2,*peer,"repair","v1","pump"],
                                     [3,*scope,"fresh","v1","pump"]]
            or order["intents"] != [[*scope,"fresh","v1",5,"confirmed",3],
                                     [*scope,"prior","v1",1,"confirmed",1],
                                     [*scope,"repair","v1",1,"queued",None],
                                     [*peer,"repair","v1",1,"confirmed",2]]):
        raise ValueError("ticket or review mismatch")
    meter = order["meter"]
    if len(meter) != 7 or meter[-1] != meter[-2]:
        raise ValueError("missing billing replay")
    outcomes = [match_epochs(steps,leases,run,meter[:n]) for n in range(4,8)]
    if outcomes != ["pending","pending","matched","matched"] or outcomes != order["outcomes"]:
        raise ValueError("incorrect synthetic reconciliation")
    return [e["at"] for e in events]


def audit(d, revision, run, *, stalled=False):
    result = review_pool(d, revision, new_epoch=5, stalled=stalled)
    if not d["flap"]:
        raise ValueError("missing second interruption")
    t = check_business(d["order"],d["steps"],d["leases"],run,revision=revision)
    a,b,c,e,f = [s["at"] for s in d["states"]]
    if not (a < t[0] < b < d["alarms"][1][5] < t[1] < t[2] < c
            < d["admitted_ns"] < t[3] < t[4] < t[5] < e < t[6] < d["alarms"][3][2] < f):
        raise ValueError("service events not aligned with training")
    prior = {
        ("ddd56d3f131496dfea869ee2b0b461217b002cea","51077227292-1"),
        ("a66484e38257374534a1e3fc9632b5517736a1ba","51193326642-1"),
        ("8059a9c5fef3b967e7f3877f6464a743c841ddbe","51272153856-1"),
    }
    if (revision,run) not in prior or "dispatch" in d:
        from alarm_review import audit as check_dispatch
        result.update(check_dispatch(d,run))
    if (revision,run) not in prior|{("3277e25ed466b1090d104d611a0f8d66f17c227c","51358527103-1")} or "planning" in d:
        from planning_review import audit as check_plans
        result.update(check_plans(d))
    return dict(result,order=JOB.number,training_units=len(d["steps"]),
                ticket_count=len(d["order"]["tickets"]),billing=d["order"]["outcomes"])


if __name__ == "__main__":
    summary = audit(json.loads(Path(sys.argv[1]).read_bytes()),sys.argv[2],sys.argv[3],stalled="--stalled" in sys.argv[4:])
    print(summary)
    if "--deadline" in sys.argv[4:] and not summary["alarm_budget_met"]:
        raise SystemExit("alarm deadline missed")
