"""Offline integration planner. No checkout, deployment or access to private sources."""
import argparse
import hashlib
import io
import json
import re
import zipfile
from graphlib import TopologicalSorter
from pathlib import Path

from priority import check_priority, priority_replay

ROOT = Path(__file__).resolve().parent


def read(name="platform.lock.json"):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def require(condition, field):
    if not condition:
        raise ValueError(field)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def plan(lock, change=None):
    require(lock["schema"] == "ascend-ai-ops/v1", "lock version")
    repos = lock["repositories"]
    require(set(repos) == {"inference-rsi", "ray-ascend"}, "repository set")
    rsi, ray = repos["inference-rsi"], repos["ray-ascend"]
    require(rsi["branch"] == "codex/service-ops-ci" and rsi["state"] == "paused"
            and rsi["commit"] is None and re.fullmatch("[0-9a-f]{7}", rsi["historical_ref"]),
            "paused inference-rsi is historical only")
    require(ray["branch"] == "codex/site-harness" and ray["state"] == "cpu-only"
            and re.fullmatch("[0-9a-f]{40}", ray["commit"]), "Ray pin")
    for val in [ray["cpu_report_sha256"], lock["cpu"]["manifest"], lock["cpu"]["checkpoint"]]:
        require(re.fullmatch("[0-9a-f]{64}", val), "SHA256")
    for repo in repos.values():
        require(type(repo["run"]) is int and repo["run"] > 0, "Actions run")
    graph = lock["ascend_target"]
    require(change is None or change in graph, "unknown component")
    for name, deps in graph.items():
        require(isinstance(deps, list) and len(set(deps)) == len(deps)
                and set(deps) <= graph.keys(), "dependencies of " + name)
    order = list(TopologicalSorter(graph).static_order())
    impacted = []
    for name in order:
        if change is None or name == change or set(graph[name]).intersection(impacted):
            impacted.append(name)
    return {"retest": impacted, "cross_repo": "blocked: inference-rsi paused",
            "ascend": "pending hardware and software qualification", "release": False,
            "evidence": {k: f"https://github.com/lsjfy-open-com/{k}/actions/runs/{v['run']}"
                         for k, v in repos.items()}}


def training_transport(seq):
    """Join only timely train receipts. The held-out call cannot train the model."""
    wire = seq["transport"]
    require(wire["schema"] == "cpu-trajectory/v1", "trajectory schema")
    batches = wire["batches"]
    leases = seq["harness"]["leases"]
    accepted = [e for e in leases if e["status"] == "returned" and e["task"] != "held"]
    require(len(batches) == len(accepted) == 16, "training batch count")
    require(len(set(b["sha256"] for b in batches)) == 16, "duplicate trajectory")
    for i, (batch, lease) in enumerate(zip(batches, accepted)):
        require(set(batch) == {"task", "attempt", "version", "bytes", "sha256"},
                "unexpected trajectory fields")
        require(batch["task"] == lease["task"] == f"train-{i}"
                and type(batch["attempt"]) is int
                and batch["attempt"] == lease["attempt"] == (2 if i == 0 else 1)
                and type(batch["version"]) is int and batch["version"] == i + 1
                and type(batch["bytes"]) is int and 0 < batch["bytes"] <= 131072
                and re.fullmatch("[0-9a-f]{64}", batch["sha256"]), "batch identity")
    require(seq["reinforced"]["version"] == len(batches) + 1, "final model version")
    return {"schema": wire["schema"], "batches": len(batches),
            "bytes": sum(b["bytes"] for b in batches),
            "index_sha256": digest(json.dumps(batches, sort_keys=True,
                                              separators=(",", ":")).encode())}


def parity(seq):
    """Check the independent direct and serialized learners in one CPU process."""
    record = seq["direct_control"]
    require(record["schema"] == "cpu-direct-control/v1"
            and record["cpu_threads"] == 1 and record["extra_tool_calls"] == 0
            and record["held_out"] == seq["reinforced"], "direct evaluation")
    checkpoints = record["checkpoints"]
    require(len(checkpoints) == 18, "missing control step")
    for i, row in enumerate(checkpoints):
        require(type(row["version"]) is int and row["version"] == i
                and re.fullmatch("[0-9a-f]{64}", row["direct"])
                and row["wire"] == row["direct"], "learner divergence")
        if i == 0:
            require(row["adam"] is None, "unexpected optimizer")
        else:
            require(re.fullmatch("[0-9a-f]{64}", row["adam"]), "missing optimizer")
    require(len({row["direct"] for row in checkpoints}) == 18
            and len({row["adam"] for row in checkpoints[1:]}) == 17, "repeated state")
    for index, name in ((0, "initial"), (1, "supervised"), (17, "reinforced")):
        require(seq[name]["version"] == index
                and seq[name]["digest"] == checkpoints[index]["direct"], "stage mismatch")
    return {
        "schema": record["schema"], "matched_versions": len(checkpoints),
        "initial": checkpoints[0]["wire"], "supervised": checkpoints[1]["wire"],
        "final": checkpoints[-1]["wire"], "extra_tool_calls": record["extra_tool_calls"],
        "checkpoints_sha256": digest(json.dumps(checkpoints, sort_keys=True,
                                                separators=(",", ":")).encode()),
    }


def paired(base, record):
    lock = candidate(base, record)
    facts = record["summary"]["parity"]
    require(facts["schema"] == "cpu-direct-control/v1" and facts["matched_versions"] == 18
            and facts["extra_tool_calls"] == 0 and facts["final"] == lock["cpu"]["checkpoint"]
            and re.fullmatch("[0-9a-f]{64}", facts["checkpoints_sha256"])
            and facts["checkpoints_sha256"] == record["control_sha256"], "paired summary")
    return lock


def extract(lock, archive):
    """Reduce a digest-pinned Ray artifact to non-identifying test facts."""
    ray = lock["repositories"]["ray-ascend"]
    require(len(archive) <= 4_000_000 and digest(archive) == ray["cpu_report_sha256"], "archive")
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        require(z.namelist() == ["cpu-report.json"] and z.infolist()[0].file_size <= 100_000, "layout")
        report = json.loads(z.read("cpu-report.json"))
    workers, seq = report["workers"], report["sequence"]
    require(report["schema"] == "cpu-bandit/v1" and len(workers) == 2, "report")
    require(all(w["probe"]["device_binding"] == "unverified" for w in workers), "CPU scope")
    trial, harness = seq["portfolio"], seq["harness"]
    manifest = trial["manifest"]
    require(manifest["checkpoint"] == seq["reinforced"]["digest"]
            and manifest["harness"] == harness["version"]
            and manifest["executor"] == harness["actor"], "rollout identity")
    encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    require(digest(encoded) == trial["manifest_digest"], "trial manifest")
    strategy = report["shadow"]["strategy"]
    result = {
        "commit": report["commit"], "archive": digest(archive),
        "versions": {"ray": report["ray"], "torch": report["torch"],
                     "checkpoint": manifest["checkpoint"], "harness": manifest["harness"],
                     "manifest": digest(encoded)},
        "nodes": len({w["node"] for w in workers}),
        "containers": len({w["container"] for w in workers}),
        "held_out": seq["held_out"], "success": harness["held_successes"],
        "stale_rejected": seq["stale_batch_rejected"], "returned": harness["logical_slot_returned"],
        "totals": trial["totals"], "shadow": strategy["shadow_recommendation"],
        "score": strategy["score"], "promote": report["shadow"]["auto_promote"]
    }


    if "priority" in seq:
        result["priority"] = priority_replay(seq)
        require(strategy["priority_calls"] == 576 and strategy["all_sequence_calls"] == 7344
                and strategy["priority_recommendation"] == result["priority"]["recommendation"]
                and strategy["decision"] == "pending", "priority accounting")
    if "direct_control" in seq:
        result["parity"] = parity(seq)
    if "transport" in seq:
        result["transport"] = training_transport(seq)
    return result


def check(lock, evidence):
    ray = lock["repositories"]["ray-ascend"]
    require(evidence["commit"] == ray["commit"] and evidence["archive"] == ray["cpu_report_sha256"]
            and evidence["versions"] == lock["cpu"], "provenance")
    require(evidence["nodes"] == evidence["containers"] == 2, "topology")
    require(evidence["success"] == evidence["held_out"] == 32, "holdout")
    require(evidence["stale_rejected"] is True and evidence["returned"] is True, "recovery")
    old, new = (evidence["totals"][p] for p in ("retry_first", "fresh_first"))
    for run in (old, new):
        require(all(type(v) is int and v >= 0 for v in run.values()), "counts")
        require(run["calls"] == 104 == run["success"] + run["expired"]
                and run["success"] + run["unmet"] == 96
                and run["retried"] + 96 - run["calls"] >= 0
                and run["protected"] <= min(12, run["success"]), "accounting")
    require(new["protected"] < old["protected"] and evidence["shadow"] == "reject",
            "priority regression must remain rejected in this fixture")
    require(evidence["score"] is None and evidence["promote"] is False, "no strategic credit")


def candidate(base, record):
    """Apply the review overlay in memory. Never replace the approved CPU pin."""
    from copy import deepcopy

    require(record["status"] == "review" and record["parent_commit"] ==
            base["repositories"]["ray-ascend"]["commit"], "candidate parent")
    lock = deepcopy(base)
    ray = lock["repositories"]["ray-ascend"]
    require(set(record["source"]) == {"commit", "run", "cpu_report_sha256"}
            and ray["commit"] != record["source"]["commit"], "candidate provenance")
    ray.update(record["source"])
    lock["cpu"] = record["versions"]
    plan(lock)
    check(lock, record["summary"])
    transfer = record["summary"]["transport"]
    require(transfer["schema"] == "cpu-trajectory/v1" and transfer["batches"] == 16
            and type(transfer["bytes"]) is int and 0 < transfer["bytes"] <= 16 * 131072
            and re.fullmatch("[0-9a-f]{64}", transfer["index_sha256"])
            and transfer["index_sha256"] == record["index_sha256"], "training transport")
    return lock


def priority_candidate(base, record):
    lock = paired(base, record)
    facts = record["summary"]["priority"]
    require(facts["manifest"] == record["priority_sha256"]
            and re.fullmatch("[0-9a-f]{64}", facts["manifest"]), "priority binding")
    check_priority(facts)
    return lock


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--changed")
    parser.add_argument("--archive", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--candidate", action="store_true")
    group.add_argument("--paired", action="store_true")
    group.add_argument("--priority", action="store_true")
    args = parser.parse_args()
    lock = read()
    sample = read("examples/ray-cpu.json")
    if args.candidate:
        record = read("examples/trajectory-candidate.json")
        lock = candidate(lock, record)
        sample = record["summary"]
    if args.paired:
        record = read("examples/paired-candidate.json")
        lock = paired(lock, record)
        sample = record["summary"]
    if args.priority:
        record = read("examples/priority-candidate.json")
        lock = priority_candidate(lock, record)
        sample = record["summary"]
    result = plan(lock, args.changed)
    result["selection"] = "review" if args.candidate else "baseline"
    if args.paired:
        result["selection"] = "paired-review"
        result["control"] = sample["parity"]
    if args.priority:
        result["selection"] = "priority-review"
        result["priority"] = sample["priority"]
    if args.archive:
        require(args.archive.stat().st_size <= 4_000_000, "archive size")
        require(extract(lock, args.archive.read_bytes()) == sample, "archived summary mismatch")
    check(lock, sample)
    result["cpu"] = "archive verified" if args.archive else "summary checked offline"
    print(json.dumps(result, indent=2))
