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
    data = json.loads((root/"examples/order-51077227292.json").read_text())
    audit(data,"ddd56d3f131496dfea869ee2b0b461217b002cea","51077227292-1")
    site = json.loads((folder/"site.json").read_text())
    requests = [json.loads((folder/f"{key}.json").read_text()) for key in ("deploy","adopt")]
    decisions = {}
    for event in data["order"]["events"]:
        _,enabled,mode,epoch,frozen = event["snapshot"]
        current = dict(site,tenant=event["scope"][0],mode=mode,epoch=epoch,
                       security="clear" if enabled and not frozen else "hold")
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
    return decisions


if __name__ == "__main__":
    print("SERVING",run(Path(sys.argv[1])))
