"""Replay audited order snapshots against the separately pinned deployment compiler."""
import json
from pathlib import Path
import subprocess
import sys

from order_review import audit


def run(folder):
    root = Path(__file__).parent
    pin = json.loads((root/"platform.lock.json").read_text())["repositories"]["ascend-serving"]
    if subprocess.check_output(["git","-C",str(folder),"rev-parse","HEAD"],text=True).strip()!=pin["commit"]:
        raise ValueError("compiler revision")
    sys.path.insert(0,str(folder.resolve()))
    from serving import compile_plan
    import sqlite3
    from canary import Window
    from canary_review import review
    from canary_audit import read, check
    from gateway_audit import receipt, check_gateway
    from proxy_review import audit as audit_proxy
    historical = "349d140d1894c4ff477515cdd6d1ddc31b299b21"
    previous = read()
    print("HISTORICAL", review(previous,historical), check(previous,historical))
    proxy = receipt("proxy")
    print("GATEWAY", audit_proxy(proxy,pin["commit"]), check_gateway(proxy,pin["commit"]))
    from recovery_review import audit as review_restart
    from restart_audit import read_restart, reconcile
    restart = read_restart()
    print("RESTART", review_restart(restart,pin["commit"]), reconcile(restart,proxy,pin["commit"]))
    from settlement_review import audit as review_usage
    from usage_audit import audit_usage
    usage = receipt("settlement")
    print("USAGE", review_usage(usage,pin["commit"]), audit_usage(usage,restart,pin["commit"]))
    raw = receipt("canary")
    print("CANARY", review(raw,pin["commit"]), check(raw,pin["commit"]))
    data = json.loads((root/"examples/order-51077227292.json").read_text())
    audit(data,"ddd56d3f131496dfea869ee2b0b461217b002cea","51077227292-1")
    site = json.loads((folder/"site.json").read_text())
    requests = [json.loads((folder/f"{key}.json").read_text()) for key in ("deploy","adopt")]
    decisions = {}
    trace = []
    db = sqlite3.connect(":memory:")
    proof = raw["runs"][2]["preview"]
    for event in data["order"]["events"]:
        _,enabled,mode,epoch,frozen = event["snapshot"]
        current = dict(site,tenant=event["scope"][0],mode=mode,epoch=epoch,
                       security="clear" if enabled and not frozen else "hold")
        if event["name"] == "open":
            old = Window(db,"before",current,dict(requests[0],revision="next",epoch=epoch),proof,1000)
        begin = len(trace)*10+1
        for i in range(begin,begin+10):
            selected = old.reserve(current,i,False,i)
            if selected == "next":
                old.confirm(i,proof[0],"repair")
        trace.append(selected)
        for request in requests:
            try:
                plan = compile_plan(current,dict(request,epoch=epoch))
            except PermissionError:
                state = "hold"
            else:
                if plan["auto_apply"]:
                    raise ValueError("unapproved deployment")
                state = len(plan["objects"])
            decisions.setdefault(event["name"],[]).append(state)
    expected = {name: ([2,0] if name in ("open","rollback","resumed") else ["hold","hold"])
                for name in ("open","frozen","takeover","telemetry_restored","reviewed","rollback","resumed")}
    if decisions != expected:
        raise ValueError(decisions)
    if trace != ["next"]+["stable"]*6:
        raise ValueError("obsolete grant reactivated")
    fresh = Window(db,"after",current,dict(requests[0],revision="next",epoch=epoch),proof,1000)
    routes = [fresh.reserve(current,i,False,i) for i in range(1,11)]
    if routes != ["stable"]*9+["next"]:
        raise ValueError("fresh scope")
    fresh.confirm(10,proof[0],"repair")
    db.close()
    print("ORDER WINDOWS",trace,routes[-1])
    return decisions


if __name__ == "__main__":
    print("SERVING",run(Path(sys.argv[1])))
