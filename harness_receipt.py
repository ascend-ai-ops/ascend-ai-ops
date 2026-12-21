"""Read only a local RSI-Harness small/seed-0 manifest and smoke report.

Recompute with Python 3.12: python3 -I harness_receipt.py data/manifest.json
run/report.json --commit <full Git SHA>. Export only the resulting JSON.
The caller establishes source provenance. This checks consistency, not authenticity.
"""
import argparse
import json
from pathlib import Path

SOURCE_COMMIT = "c62a2eeb615eef61f4b55f13426370a3aa384afe"
_TASKS = "1dbabc304eef000c9a427d990e27c3fa86f49181ee18214d2a3d3e789814969b"
_MODEL = "293eeecb95487d9ce19116313957d3d88689aaba68187af7f0416787f9bccf3c"
_SCHEMA = "rsi-harness.telecom-smoke.v1"
_SCOPE = "synthetic_scripted_control_flow_only"
_COUNTS = {
    "tasks": 167, "train": 57, "val": 44, "test": 44, "regression": 22,
    "val_required_at_base_rate_0_5": 393, "children": 2, "accepted": 1,
    "rejected": 1, "failed": 0, "holdout_trials": 44, "holdout_infra_failed": 0,
}


def _require(ok):
    if not ok:
        raise ValueError("inconsistent RSI-Harness smoke evidence")


def _integer(value, expected):
    _require(type(value) is int and value == expected)


def validate(receipt, commit):
    """Fail closed on drift, extra claims, or a commit other than the tested pin."""
    _require(commit == SOURCE_COMMIT and type(receipt) is dict)
    counts = receipt.get("counts")
    _require(type(counts) is dict and all(type(v) is int for v in counts.values()))
    _require(receipt.get("underpowered") is True and receipt.get("holdout_used") is True)
    _require(receipt == {
        "schema": _SCHEMA, "source_commit": commit, "counts": _COUNTS, "scope": _SCOPE,
        "underpowered": True, "holdout_used": True,
    })
    return receipt


def extract(manifest, report, commit):
    """Validate local inputs, then project a closed set of aggregate fields."""
    try:
        splits, tasks = manifest["splits"], manifest["tasks_file"]
        summary, power, test = report["summary"], report["power"], report["final_test"]
        _require(manifest["domain"] == "telecom_nlq" and set(splits) == {"train", "val", "test", "regression"})
        _integer(manifest["generate"]["seed"], 0)
        _require(tasks["sha256"] == _TASKS and report["identity"]["model"] == _MODEL)
        _integer(report["schema_version"], 1)
        _require(report["mode"] == "smoke")
        _require(report["status"] == "passed" and set(report["gateway_usage"]["by_model"]) == {"smoke"})
        for split in ("train", "val", "regression"):
            _require(report["dataset"][split + "_tasks"] == splits[split]["digest"])
        _integer(power["n_val"], splits["val"]["tasks"])
        _integer(test["n_tasks"], splits["test"]["tasks"])
        _integer(test["k"], 1)
        _require(test["seal_used"] is True and test["winner_source"] == "candidate")
        _integer(test["metrics"]["n_trials"], test["n_trials"])
        children = [c for g in report["generations"] for c in g["children"]]
        _require(sorted(c["status"] for c in children) == ["accepted", "rejected"])
        winner = next(c for c in children if c["status"] == "accepted")
        _require(bool(winner["digest"]) and winner["digest"] == report["winner"]["digest"] == test["candidate_digest"])
        counts = {
            "tasks": tasks["count"], **{name: split["tasks"] for name, split in splits.items()},
            "val_required_at_base_rate_0_5": power["required_tasks_at_base_rate_0_5"],
            **{k: summary[k] for k in ("children", "accepted", "rejected", "failed")},
            "holdout_trials": test["n_trials"], "holdout_infra_failed": test["infra_failed"],
        }
        return validate({
            "schema": _SCHEMA, "source_commit": commit, "counts": counts, "scope": _SCOPE,
            "underpowered": power["underpowered"], "holdout_used": report["holdout_used"],
        }, commit)
    except (TypeError, AttributeError, KeyError) as error:
        raise ValueError("malformed RSI-Harness report or manifest") from error


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--commit", required=True)
    args = parser.parse_args()
    receipt = extract(json.loads(args.manifest.read_text(encoding="utf-8")),
                      json.loads(args.report.read_text(encoding="utf-8")), args.commit)
    print(json.dumps(receipt, sort_keys=True, indent=2))
