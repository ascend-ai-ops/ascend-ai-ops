"""Offline integration planner. No checkout, deployment or access to private sources."""
import argparse
import hashlib
import io
import json
import re
import zipfile
from graphlib import TopologicalSorter
from pathlib import Path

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
    return {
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--changed")
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    lock = read()
    result = plan(lock, args.changed)
    sample = read("examples/ray-cpu.json")
    if args.archive:
        require(args.archive.stat().st_size <= 4_000_000, "archive size")
        require(extract(lock, args.archive.read_bytes()) == sample, "archived summary mismatch")
    check(lock, sample)
    result["cpu"] = "archive verified" if args.archive else "summary checked offline"
    print(json.dumps(result, indent=2))
