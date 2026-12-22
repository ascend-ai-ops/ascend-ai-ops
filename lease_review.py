"""Offline audit of the fixed takeover schedule, independent of Ray and Torch."""
import json
from pathlib import Path
import re
import sys


def audit(data, revision):
    if data["commit"] != revision or data["auto_promote"] is not False:
        raise ValueError("invalid run")
    (a, start, status), (b, end, final) = data["leases"]
    if (not all(isinstance(x,str) and x.isdigit() for x in (a,b)) or a == b
            or (start,end) != (1,3) or status != "released" or final != "released"):
        raise ValueError("slot ownership")
    expected = []
    for worker, first in ((a,1),(b,4)):
        for step in range(first, first+3):
            expected.extend([[worker,"prepare",step],[worker,"publish","committed"]])
        if worker == a:
            expected.extend([[a,"publish","duplicate"],[a,"prepare",4],
                             [a,"publish","denied"],[a,"prepare","denied"],
                             [a,"publish","denied"],[b,"capacity","held"],[a,"prepare","denied"]])
    expected.extend([[a,"publish","denied"],[b,"publish","denied"]])
    if data["events"] != expected:
        raise ValueError("takeover sequence")
    rows = data["steps"]
    if ([row[:3] for row in rows] != [[n,a,1] if n<=3 else [n,b,3] for n in range(1,7)]
            or len({r[3] for r in rows}) != 6
            or not all(re.fullmatch("[a-f0-9]{64}",r[3]) for r in rows)):
        raise ValueError("progress ledger")
    result = data["restored"]
    if (result != data["continuous"] or result["version"] != 7 or result["exact_matches"] != 32
            or not re.fullmatch("[a-f0-9]{64}", result["digest"])
            or not 0 <= result["expected_reward"] <= 1):
        raise ValueError("resume divergence")
    return dict(computed=sum(m=="prepare" and type(v) is int for _,m,v in data["events"]),
                effective=len(rows), rejected=sum(v=="denied" for _,m,v in data["events"]),
                logical_units=len(rows), release=False)


if __name__ == "__main__":
    print(audit(json.loads(Path(sys.argv[1]).read_bytes()), sys.argv[2]))
