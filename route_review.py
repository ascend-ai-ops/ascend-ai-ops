"""Check route-bound training work without rerunning the policy."""
import json
from pathlib import Path
import re
import sys

from path_replay import DIGEST, recorded


def audit(data, revision):
    if data["commit"] != revision or data["archive"] != DIGEST or data["release"] is not False:
        raise ValueError("source or promotion")
    expected = []
    count = 0
    for i, (case, route) in enumerate(recorded()):
        outcome = {1:"committed",2:"denied",3:"denied",10:"committed"}.get(i)
        count += outcome == "committed"
        expected.append([case,route,outcome,{0:1,1:2,2:2,9:2}.get(i),count])
    if data["events"] != expected or data["retries"] != ["denied","denied"]:
        raise ValueError("wrong progress during cutover")
    if data["leases"] != [[k,"released"] for k in ("east","west","east")]:
        raise ValueError("leaked lease")
    rows = data["progress"]
    if ([r[:3] for r in rows] != [[1,"east",1],[2,"east",1]] or rows[0][3]==rows[1][3]
            or not all(re.fullmatch("[0-9a-f]{64}",r[3]) for r in rows)):
        raise ValueError("invalid receipts")
    model = data["restored"]
    if (model != data["continuous"] or model["version"] != 3 or not 0<=model["expected_reward"]<=1
            or not re.fullmatch("[0-9a-f]{64}",model["digest"])):
        raise ValueError("model mismatch")
    return dict(prepared=4, effective=2, discarded=2, stale_retries=2, release=False)


if __name__ == "__main__":
    print(audit(json.loads(Path("routed.json").read_bytes()),sys.argv[1]))
