"""Replay both published runs from their uncompressed clock receipts."""
import hashlib
import json
from pathlib import Path
from noise_review import assess


def diagnostics(result):
    groups = result["groups"]
    noise = result["limits"]["noise_ns"]
    # Even a zero-latency candidate cannot beat this strict absolute threshold.
    impossible = [i for i, g in enumerate(groups, 1) if g["mixed"]["peak"] <= noise]
    return dict(impossible=impossible, late={
        arm: sum(g[arm]["late"] for g in groups)
        for arm in ("mixed", "feedback", "protected")
    })


def replay():
    folder = Path(__file__).parent / "examples"
    index = json.loads((folder / "noise-index.json").read_text())
    results = {}
    for run, source in index.items():
        raw = (folder / f"noise-{int(run)}.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != source["raw"]:
            raise ValueError(f"receipt changed for run {run}")
        report = json.loads(raw)
        if report["commit"] != source["commit"]:
            raise ValueError(f"revision changed for run {run}")
        results[run] = assess(report)
        if results[run] != source["review"]:
            raise ValueError(f"decision mismatch for run {run}")
    return results


if __name__ == "__main__":
    for run, result in replay().items():
        print(run, result["limits"], diagnostics(result), "release", result["release"])
