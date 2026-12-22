"""Reconstruct scheduling decisions and per-arm totals from retained receipts."""
import hashlib
import json
from pathlib import Path
from statistics import median
from pulse_review import assess, ARMS


def totals(review):
    groups = review["groups"]
    results = dict(impossible=sum(g["impossible"] for g in groups))
    for arm in ARMS:
        rows = [g[arm] for g in groups]
        results[arm] = dict(
            median={k: median(r[k] for r in rows)
                    for k in ("peak", "quiet", "steps", "wait_ns", "wall_ns", "cpu_ns")},
            total={k: sum(r[k] for r in rows)
                   for k in ("throttled", "throttled_us", "late", "late_before_decode",
                             "late_with_throttle", "limits")},
            passed=sum(g["decisions"][arm]["eligible"] for g in groups) if arm != "mixed" else None)
    return results


def replay():
    folder = Path(__file__).parent / "examples"
    index = json.loads((folder / "pulse-index.json").read_text())
    verdicts = {}
    for run, item in index.items():
        raw = (folder / f"pulse-{int(run)}.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != item["raw"]:
            raise ValueError("modified CPU receipt")
        report = json.loads(raw)
        if report["commit"] != item["commit"]:
            raise ValueError("revision mismatch")
        review = assess(report)
        if review != item["review"] or totals(review) != item["totals"]:
            raise ValueError("changed CPU verdict")
        verdicts[run] = dict(review, commit=report["commit"])
    return verdicts


if __name__ == "__main__":
    for run, review in replay().items():
        print(run, review["limits"], totals(review))
