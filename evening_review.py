"""Recompute the service ledger without executing the queue selection code."""
import json
from pathlib import Path
import sys

from alarm_reserve import verify
from evening import audit, trace

EXPECTED = ("fifo-7", "priority-7", "paired-7", "balanced-7", "paired-20", "balanced-20")
EXTRA = ("closing-7", "closing-20")


def review(data, commit, extra=True, reserve=False):
    results = data["results"]
    matrix = EXPECTED + (EXTRA if extra else ())
    cases = data["reserve"] if reserve else {}
    backup_calls = sum(len(e["report"]["receipts"]) for e in cases.values())
    if (data["commit"] != commit or data["actors"] != 3 or data["returned"] != 3
            or data["dedicated_calls"] != 0 or data["auto_promote"] is not False
            or data["confirmed_epochs"] != (len(matrix) + len(cases)) * 25 or set(results) != set(matrix)
            or data["shared_calls"] != backup_calls + sum(len(r["receipts"]) for r in results.values())):
        raise ValueError("invalid run envelope")
    ledger = {}
    for name in matrix:
        arm, offset = name.split("-")
        row = results[name]
        if row["held"] != [9] or row != audit(trace(int(offset)), row["receipts"], [9], arm):
            raise ValueError("inconsistent receipts")
        scores = row["scores"]
        failures = [k for k, v in scores.items() if v["on_time"] != v["offered"]]
        ledger[name] = dict(missed=failures, pending=row["unfinished"],
                            api_p95=scores["api"]["p95_ticks"],
                            training_p95=scores["train"]["p95_ticks"])
    recovery = verify(cases, results["closing-7"]) if reserve else None
    return dict(windows=ledger, recovery=recovery, release=False, retry="independent_trace")


if __name__ == "__main__":
    print(json.dumps(review(json.loads(Path(sys.argv[1]).read_text()), sys.argv[2], reserve=True), indent=2))
