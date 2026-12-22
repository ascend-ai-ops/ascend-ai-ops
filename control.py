"""Offline integration planner. No checkout, deployment or access to private sources."""
import argparse
import hashlib
import io
import json
import re
import zipfile
from graphlib import TopologicalSorter
from pathlib import Path

import engine_pair
import upstreams
import harness_receipt
import peer_review
import load_review
import sandbox_link
from portfolio import CORE, entrypoints, inventory, validate_registry
from quota import check_quota, quota_replay, verify_sandbox, verify_telemetry
from services import check_dependencies, check_services, service_replay
from priority import check_priority, priority_replay

ROOT = Path(__file__).resolve().parent


def read(name="platform.lock.json"):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def require(condition, field):
    if not condition:
        raise ValueError(field)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def plan(lock, change=None, *, repositories=(), components=()):
    require(lock["schema"] == "ascend-ai-ops/v2", "lock version")
    repos = lock["repositories"]
    validate_registry(lock)
    rsi, ray = repos["inference-rsi"], repos["ray-ascend"]
    require(rsi["branch"] == "codex/service-ops-ci" and rsi["state"] == "paused"
            and rsi["commit"] is None and re.fullmatch("[0-9a-f]{7}", rsi["historical_ref"]),
            "paused inference-rsi is historical only")
    require(ray["branch"] == "codex/site-harness" and ray["state"] == "cpu-only"
            and re.fullmatch("[0-9a-f]{40}", ray["commit"]), "Ray pin")
    for val in [ray["cpu_report_sha256"], lock["cpu"]["manifest"], lock["cpu"]["checkpoint"]]:
        require(re.fullmatch("[0-9a-f]{64}", val), "SHA256")
    for name in CORE:
        repo = repos[name]
        require(type(repo["run"]) is int and repo["run"] > 0, "Actions run")
    graph = lock["ascend_target"]
    require(change is None or change in graph, "unknown component")
    require(not (repositories and change is not None), "use repositories or one component")
    require(set(repositories) <= repos.keys(), "unknown repository")
    roots = {key for name in repositories for key in entrypoints(name)}
    require(set(components) <= graph.keys(), "unknown dependency")
    roots.update(components)
    if change is not None:
        roots.add(change)
    for name, deps in graph.items():
        require(isinstance(deps, list) and len(set(deps)) == len(deps)
                and set(deps) <= graph.keys(), "dependencies of " + name)
    require("inference-rsi" in graph.get("service-replay", []), "paused replay dependency")
    order = list(TopologicalSorter(graph).static_order())
    all_components = not repositories and not components and change is None
    impacted, blocked = [], []
    for name in order:
        if name == "inference-rsi" or set(graph[name]).intersection(blocked):
            blocked.append(name)
        if all_components or name in roots or set(graph[name]).intersection(impacted):
            impacted.append(name)
    paused = [key for key in impacted if key in blocked]
    consumers = set(repositories)
    if "RSI-Infra" in consumers:
        consumers.add("RSI-Harness")
    return {"retest": impacted, "repository_reviews": sorted(consumers), "blocked_by_pause": paused,
            "review_only": [key for key in impacted if key not in blocked],
            "changed_repositories": sorted(set(repositories)),
            "cross_repo": "blocked: inference-rsi paused" if paused else "review only",
            "ascend": "pending hardware and software qualification", "release": False,
            "evidence": {k: f"https://github.com/ascend-ai-ops/{k}/actions/runs/{repos[k]['run']}"
                         for k in CORE}}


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


def tenant_replay(seq):
    """Reconcile synthetic actor leases and concurrent intervals on one Ray node."""
    report = seq["tenants"]
    manifest = seq["portfolio"]["manifest"]
    require(report["schema"] == "cpu-tenants/v1" and report["calls"] == 40
            and report["capacity_returned"] is True, "tenant scope")
    require(report["node"] == seq["harness"]["node"]
            and report["workload"] == manifest["workload"], "tenant binding")
    names = ["red", "blue"]
    actors = report["actors"]
    require(set(actors) == set(report["events"]) == set(names)
            and all(isinstance(v, str) and v for v in actors.values())
            and len(set(actors.values()) | {manifest["executor"], manifest["producer"]}) == 4,
            "tenant actors")
    denials = ["cross_key_denials", "cross_receipt_denials", "replay_denials"]
    require(all(report[k] == 2 for k in denials), "tenant denials")
    intervals = {}
    for i, name in enumerate(names):
        events = report["events"][name]
        schedule = [(g, a) for g in range(4) for a in ([1, 2] if g == i * 2 else [1])]
        require(len(events) == len(schedule), "tenant attempts")
        last = 0
        for e, (group, attempt) in zip(events, schedule):
            slow = group == i * 2 and attempt == 1
            require(e["task"] == f"{name}/{group}" and e["attempt"] == attempt
                    and e["calls"] == 4 and e["wait_expired"] is False, "tenant order")
            require(e["status"] == ("expired" if slow else "returned")
                    and e["delay_ms"] == (750 if slow else 40)
                    and e["timeout_ns"] == (10 if slow else 10000) * 1_000_000
                    and e["success"] == (0 if slow else 4), "tenant outcome")
            require(last <= e["start"] and e["end"] - e["start"] >= e["delay_ms"] * 1_000_000
                    and e["elapsed_ns"] >= e["end"] - e["start"]
                    and (e["elapsed_ns"] >= e["timeout_ns"]) == slow, "tenant lease")
            intervals[name, group, attempt] = e["start"], e["end"]
            last = e["end"]
    for i, name in enumerate(names):
        start, end = intervals[name, i * 2, 1]
        for group in (i * 2, i * 2 + 1):
            left, right = intervals[names[1 - i], group, 1]
            require(start <= left < right <= end, "no peer overlap")
    return {"schema": report["schema"], "claims": len(actors), "calls": report["calls"],
            "peer_groups_during_expiry": 4, "expired": 8, "retried": 8,
            "accepted": 32, "denials": sum(report[k] for k in denials),
            "capacity_returned": report["capacity_returned"]}


def verify_drain(seq):
    tenants = seq["tenants"]
    control = tenants["admission"]
    require(control["schema"] == "cpu-drain/v1" and set(control["audit"]) == {"red", "blue"},
            "admission schema")
    for name, audit in control["audit"].items():
        events = tenants["events"][name]
        expired, = [i for i, e in enumerate(events) if e["status"] == "expired"]
        require(events[expired + 1]["task"] == events[expired]["task"]
                and events[expired + 1]["attempt"] == 2, "drained task not retried")
        prior = expired
        after = prior + 1
        expected = [[1, "draining", "pause", prior], [1, "draining", "duplicate", prior],
                    [1, "draining", "blocked", prior], [1, "draining", "refused", prior],
                    [1, "paused", "refused", after], [2, "open", "resume", after],
                    [2, "open", "duplicate", after], [2, "open", "stale", after]]
        require(json.dumps(audit) == json.dumps(expected), "tenant control order")
    return {"schema": control["schema"], "drains": 2, "resumes": 2,
            "blocked_resumes": 2, "refused_attempts": 4,
            "ignored_duplicates": 4, "ignored_stale": 2}


def verify_restart(seq):
    tenants = seq["tenants"]
    recovery = tenants["recovery"]
    require(recovery["schema"] == "cpu-restart/v1" and set(recovery["audit"]) == {"red", "blue"},
            "restart schema")
    for name, audit in recovery["audit"].items():
        events = tenants["events"][name]
        expired, = [e for e in events if e["status"] == "expired"]
        attempts = [e for e in events if e["task"] == expired["task"]]
        require([(e["attempt"], e["status"]) for e in attempts] == [(1, "expired"), (2, "returned")],
                "restart attempt count")
        expected = dict(task=expired["task"], exit_code=73, before="blocked", peer="foreign",
                        terminal="closed", claims=["granted", "spent"], replay="duplicate", final="spent")
        require(audit == expected and type(audit["exit_code"]) is int, "restart authorization")
    return {"schema": recovery["schema"], "interruptions": 2, "blocked": 2,
            "foreign_denials": 2, "competing_requests": 4, "grants": 2, "replay_denials": 2}


def verify_delivery(seq):
    tenants = seq["tenants"]
    delivery = tenants["delivery"]
    require(delivery["schema"] == "cpu-delivery/v1" and set(delivery["audit"]) == {"red", "blue"},
            "delivery schema")
    for name, audit in delivery["audit"].items():
        retry, = [e for e in tenants["events"][name] if e["attempt"] == 2]
        require(retry["status"] == "returned" and retry["calls"] == 4
                and retry["task"] == tenants["recovery"]["audit"][name]["task"],
                "unmatched retry")
        dropped = name == "red"
        expected = dict(task=retry["task"], attempt=2, fault="request" if dropped else "reply",
                        observed="fenced" if dropped else "completed", starts=[0 if dropped else 1, 1],
                        terminal="completed", foreign="unknown", old_key="denied")
        require(json.dumps(audit, sort_keys=True) == json.dumps(expected, sort_keys=True),
                "unsafe delivery recovery")
    return {"schema": "cpu-delivery/v1", "requests_fenced": 1, "replies_restored": 1,
            "foreign_denials": 2, "old_key_denials": 2, "retry_starts": 2, "extra_calls": 0}


def verify_handoff(seq):
    tenants = seq["tenants"]
    data = tenants["handoff"]
    original = tenants["actors"]["red"]
    peer = tenants["actors"]["blue"]
    current = data["current"]
    manifest = seq["portfolio"]["manifest"]
    require(isinstance(current, str) and current and current not in
            (original, peer, manifest["executor"], manifest["producer"]), "successor identity")
    expected = dict(schema="cpu-handoff/v1", task="red/1", previous=original,
                    current=current, node=tenants["node"], lost_reply=True, sealed=True,
                    writer_denied=True, denied_attempts=2)
    require(json.dumps(data, sort_keys=True) == json.dumps(expected, sort_keys=True),
            "handoff evidence")
    red = tenants["events"]["red"]
    blue = tenants["events"]["blue"]
    require([e["executor"] for e in red] == [original] * 3 + [current] * 2
            and [e["executor"] for e in blue] == [peer] * 5, "handoff execution order")
    require([(e["task"], e["attempt"], e["status"], e["success"]) for e in red[2:]]
            == [(f"red/{i}", 1, "returned", 4) for i in (1, 2, 3)], "handoff continuity")
    return {"schema": "cpu-handoff/v1", "replacements": 1, "receipts_recovered": 1,
            "retired_grants_denied": 2, "successor_calls": 8, "reexecutions": 0}


def verify_ack(seq):
    evidence = seq["acknowledgements"]
    batches = seq["transport"]["batches"]
    checks = seq["direct_control"]["checkpoints"]
    require(evidence["schema"] == "cpu-update-ack/v1" and len(batches) == 16
            and len(checks) == 18 and len(evidence["records"]) == 3, "acknowledgement scope")
    for i, row in zip((0, 7, 15), evidence["records"]):
        batch, checkpoint = batches[i], checks[i + 2]
        require(checkpoint["version"] == i + 2 and checkpoint["wire"] == checkpoint["direct"]
                and batch["version"] == i + 1 and batch["task"] == f"train-{i}"
                and batch["attempt"] == (2 if i == 0 else 1), "acknowledgement binding")
        expected = dict(task=batch["task"], attempt=batch["attempt"], packet=batch["sha256"],
                        version=i + 2, weights=checkpoint["direct"], adam=checkpoint["adam"],
                        duplicate="stale", unrelated="denied")
        require(json.dumps(row, sort_keys=True) == json.dumps(expected, sort_keys=True),
                "unverified training receipt")
    return {"schema": evidence["schema"], "recovered_versions": [2, 9, 17],
            "stale_rejections": 3, "unrelated_denials": 3, "extra_updates": 0}


def verify_resume(seq, workers):
    data = seq["resume"]
    learner, = [w for w in workers if w["role"] == "learner"]
    previous, current = learner["actor"], data["current"]
    occupied = {w["actor"] for w in workers} | set(seq["tenants"]["actors"].values())
    occupied.update((seq["tenants"]["handoff"]["current"], seq["harness"]["actor"]))
    require(isinstance(current, str) and current and current not in occupied, "new learner identity")
    ack = seq["acknowledgements"]["records"][1]
    require(ack["version"] == 9 and ack["task"] == "train-7", "resume boundary")
    expected = dict(schema="cpu-learner-resume/v1", previous=previous, current=current,
                    node=learner["node"], version=9, weights=ack["weights"], adam=ack["adam"],
                    packet=ack["packet"], duplicate="stale", receipt_matched=True,
                    owners=[previous] * 8 + [current] * 8)
    require(json.dumps(data, sort_keys=True) == json.dumps(expected, sort_keys=True),
            "learner recovery")
    return {"schema": data["schema"], "restored_version": 9, "replacement_count": 1,
            "remaining_updates": 8, "stale_rejections": 1, "receipt_matched": True}


def verify_publication(seq):
    data, recovery = seq["publication"], seq["resume"]
    checkpoints = seq["direct_control"]["checkpoints"]
    before, after = checkpoints[8:10]
    require(before["version"] == 8 and after["version"] == 9
            and before["wire"] != after["wire"] and after["wire"] == recovery["weights"],
            "publication boundary")
    expected = dict(schema="cpu-publication/v1", fault="exit_before_ack",
                    before=before["wire"], after=after["wire"], version=9,
                    retired="retired", repeated="stale", sender=recovery["current"])
    require(json.dumps(data, sort_keys=True) == json.dumps(expected, sort_keys=True),
            "sampler publication")
    return {"schema": data["schema"], "recovered_before_ack": 1, "published_version": 9,
            "retired_denials": 1, "duplicate_denials": 1}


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


    tenant_calls = 0
    if "tenants" in seq:
        result["tenants"] = tenant_replay(seq)
        if "admission" in seq["tenants"]:
            result["drain"] = verify_drain(seq)
        if "recovery" in seq["tenants"]:
            require("drain" in result, "restart without admission audit")
            result["restart"] = verify_restart(seq)
        if "delivery" in seq["tenants"]:
            require("restart" in result, "delivery without retry authorization")
            result["delivery"] = verify_delivery(seq)
        if "handoff" in seq["tenants"]:
            require("delivery" in result, "handoff without delivery evidence")
            result["handoff"] = verify_handoff(seq)
        tenant_calls = result["tenants"]["calls"]
        require(strategy["tenant_calls"] == tenant_calls, "tenant accounting")
    service_calls = 0
    if "services" in seq:
        require("priority" in seq, "missing priority comparison")
        result["services"] = service_replay(seq)
        service_calls = sum(arm["calls"] for arm in result["services"]["totals"].values())
        require(strategy["service_calls"] == service_calls == 288
                and strategy["service_recommendation"] == result["services"]["recommendation"],
                "service accounting")
    if "dependencies" in seq:
        require("services" in result, "missing service control")
        result["dependencies"] = service_replay(seq, dependency=True)
        additional = sum(a["calls"] for a in result["dependencies"]["totals"].values())
        require(strategy["dependency_calls"] == additional == 360
                and strategy["dependency_recommendation"] == result["dependencies"]["recommendation"],
                "dependency comparison cost")
        service_calls += additional
    if "quota" in seq:
        require("dependencies" in result, "missing dependency control")
        result["quota"] = quota_replay(seq)
        quota_calls = sum(t["calls"] for arm in result["quota"]["totals"].values() for t in arm.values())
        require(strategy["quota_calls"] == quota_calls == 256
                and strategy["quota_recommendation"] == result["quota"]["recommendation"],
                "quota comparison cost")
        service_calls += quota_calls
    if "sandbox" in seq:
        require("quota" in result, "missing sandbox quotas")
        result["sandbox"] = verify_sandbox(seq)
        require(result["sandbox"]["charged_calls"] == strategy["quota_calls"], "unmatched sandbox cost")
    if "telemetry" in seq:
        require("sandbox" in result, "missing telemetry evidence")
        result["telemetry"] = verify_telemetry(seq)
    if "priority" in seq:
        result["priority"] = priority_replay(seq)
        require(strategy["priority_calls"] == 576 and strategy["all_sequence_calls"] == 7344 + tenant_calls + service_calls
                and strategy["priority_recommendation"] == result["priority"]["recommendation"]
                and strategy["decision"] == "pending", "priority accounting")
    if "batching" in seq:
        require("telemetry" in result, "missing monitoring regression")
        result["batching"] = batching_summary(seq, workers)
    if "peer_monitor" in seq:
        require("batching" in result, "missing decoder regression")
        result["peer_monitor"] = peer_review.summarize(seq, workers)
    if "load_trial" in seq:
        require("peer_monitor" in result, "missing peer regression")
        result["load_trial"] = load_review.summarize(seq)
    if "direct_control" in seq:
        result["parity"] = parity(seq)
    if "transport" in seq:
        result["transport"] = training_transport(seq)
    if "acknowledgements" in seq:
        require("transport" in result and "parity" in result, "missing update references")
        result["ack"] = verify_ack(seq)
    if "resume" in seq:
        require("ack" in result and "handoff" in result, "missing learner references")
        result["resume"] = verify_resume(seq, workers)
    if "publication" in seq:
        require("resume" in result, "publication without replacement")
        result["publication"] = verify_publication(seq)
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


def tenant_candidate(base, record):
    lock = priority_candidate(base, record)
    facts = record["summary"]["tenants"]
    require(facts == {"schema": "cpu-tenants/v1", "claims": 2, "calls": 40,
                      "peer_groups_during_expiry": 4, "expired": 8, "retried": 8,
                      "accepted": 32, "denials": 6, "capacity_returned": True},
            "tenant exercise incomplete")
    return lock


def drain_candidate(base, record):
    lock = tenant_candidate(base, record)
    require(record["summary"]["drain"] == {
        "schema": "cpu-drain/v1", "drains": 2, "resumes": 2, "blocked_resumes": 2,
        "refused_attempts": 4, "ignored_duplicates": 4, "ignored_stale": 2,
    }, "tenant drain incomplete")
    return lock


def restart_candidate(base, record):
    lock = drain_candidate(base, record)
    require(record["summary"].get("restart") == {
        "schema": "cpu-restart/v1", "interruptions": 2, "blocked": 2, "foreign_denials": 2,
        "competing_requests": 4, "grants": 2, "replay_denials": 2,
    }, "retry authorization incomplete")
    return lock


def delivery_candidate(base, record):
    lock = restart_candidate(base, record)
    expected = {
        "schema": "cpu-delivery/v1", "requests_fenced": 1, "replies_restored": 1,
        "foreign_denials": 2, "old_key_denials": 2, "retry_starts": 2, "extra_calls": 0,
    }
    require(json.dumps(record["summary"].get("delivery"), sort_keys=True) ==
            json.dumps(expected, sort_keys=True), "delivery evidence incomplete")
    return lock


def handoff_candidate(base, record):
    lock = delivery_candidate(base, record)
    expected = {
        "schema": "cpu-handoff/v1", "replacements": 1, "receipts_recovered": 1,
        "retired_grants_denied": 2, "successor_calls": 8, "reexecutions": 0,
    }
    require(json.dumps(record["summary"].get("handoff"), sort_keys=True) ==
            json.dumps(expected, sort_keys=True), "handoff evidence incomplete")
    return lock


def ack_candidate(base, record):
    lock = handoff_candidate(base, record)
    expected = {
        "schema": "cpu-update-ack/v1", "recovered_versions": [2, 9, 17],
        "stale_rejections": 3, "unrelated_denials": 3, "extra_updates": 0,
    }
    require(json.dumps(record["summary"].get("ack"), sort_keys=True) ==
            json.dumps(expected, sort_keys=True), "acknowledgement evidence incomplete")
    return lock


def resume_candidate(base, record):
    lock = ack_candidate(base, record)
    expected = {
        "schema": "cpu-learner-resume/v1", "restored_version": 9, "replacement_count": 1,
        "remaining_updates": 8, "stale_rejections": 1, "receipt_matched": True,
    }
    require(json.dumps(record["summary"].get("resume"), sort_keys=True) ==
            json.dumps(expected, sort_keys=True), "learner resume evidence incomplete")
    return lock


def publication_candidate(base, record):
    lock = resume_candidate(base, record)
    expected = {
        "schema": "cpu-publication/v1", "recovered_before_ack": 1, "published_version": 9,
        "retired_denials": 1, "duplicate_denials": 1,
    }
    require(json.dumps(record["summary"].get("publication"), sort_keys=True) ==
            json.dumps(expected, sort_keys=True), "publication evidence incomplete")
    return lock


def services_candidate(base, record):
    lock = publication_candidate(base, record)
    facts = record["summary"].get("services")
    require(facts and facts["manifest"] == record.get("services_sha256")
            and re.fullmatch("[0-9a-f]{64}", facts["manifest"]), "service binding")
    check_services(facts)
    return lock


def dependencies_candidate(base, record):
    lock = services_candidate(base, record)
    facts = record["summary"].get("dependencies")
    require(facts and facts["manifest"] == record.get("dependencies_sha256")
            and re.fullmatch("[0-9a-f]{64}", facts["manifest"]), "dependency binding")
    check_dependencies(facts)
    return lock


def quota_candidate(base, record):
    lock = dependencies_candidate(base, record)
    facts = record["summary"].get("quota")
    require(facts and facts["manifest"] == record.get("quota_sha256")
            and re.fullmatch("[0-9a-f]{64}", facts["manifest"]), "quota binding")
    check_quota(facts)
    return lock


def sandbox_candidate(base, record):
    lock = quota_candidate(base, record)
    facts = record["summary"].get("sandbox")
    expected = dict(schema="cpu-process/v1", backend="local-process", reclaimed=64,
                    interrupted=26, charged_calls=256, retry_leases=14, active=0)
    require(json.dumps(facts, sort_keys=True) == json.dumps(expected, sort_keys=True),
            "sandbox evidence incomplete")
    return lock


def telemetry_candidate(base, record):
    lock = sandbox_candidate(base, record)
    facts = record["summary"].get("telemetry")
    box = record["summary"]["sandbox"]
    expected = dict(schema="cpu-prometheus/v1", scope="worker-loopback", samples=17,
                    active_samples=8, stopped=True, errors=0,
                    final=[box["charged_calls"], box["retry_leases"] * 4,
                           box["reclaimed"], box["interrupted"]])
    require(json.dumps(facts, sort_keys=True) == json.dumps(expected, sort_keys=True),
            "telemetry evidence incomplete")
    return lock


def validate_batching(facts):
    """One ABBA diagnostic, never a throughput forecast or promotion gate."""
    expected = dict(schema="cpu-batching/v1", requests_per_pass=32,
                    warmup_passes=2, tool_calls=0, decision="retest", auto_promote=False,
                    columns=["batch_size", "generate_calls", "forward_calls", "actor_wall_ns"])
    require(isinstance(facts, dict) and set(facts) == set(expected) | {"samples"},
            "batching fields")
    require(json.dumps({k: facts[k] for k in expected}) == json.dumps(expected),
            "batching scope")
    samples = facts["samples"]
    order = (4, 16, 4, 16, 16, 4)
    require(isinstance(samples, list) and len(samples) == len(order), "batching order")
    for row, width in zip(samples, order):
        require(isinstance(row, list) and len(row) == 4
                and all(type(v) is int and v > 0 for v in row)
                and row[:3] == [width, 32 // width, 64 // width], "batching sample")


def batching_summary(seq, workers):
    """Check rollout provenance before dropping worker identifiers."""
    probe = dict(seq["batching"])
    manifest = seq["portfolio"]["manifest"]
    owners = [w for w in workers if w["role"] == "rollout"]
    require(len(owners) == 1 and probe.pop("actor", None) == owners[0]["actor"] == manifest["producer"]
            and probe.pop("node", None) == owners[0]["node"]
            and type(probe.get("version")) is int
            and probe.pop("version") == manifest["version"] == 17
            and probe.pop("checkpoint", None) == manifest["checkpoint"]
            and probe.pop("workload", None) == manifest["workload"]
            and seq["held_out"] == 32, "batching provenance")
    validate_batching(probe)
    return probe


def batching_candidate(base, record):
    lock = telemetry_candidate(base, record)
    validate_batching(record["summary"].get("batching"))
    return lock


def peer_candidate(base, record):
    lock = batching_candidate(base, record)
    peer_review.validate(record["summary"].get("peer_monitor"))
    return lock


def load_candidate(base, record):
    lock = peer_candidate(base, record)
    load_review.validate(record["summary"].get("load_trial", {}))
    return lock


REVIEWS = {
    "load": ("load", load_candidate, "load-review"),
    "peer": ("peer", peer_candidate, "peer-review"),
    "batching": ("batching", batching_candidate, "batching-review"),
    "telemetry": ("telemetry", telemetry_candidate, "telemetry-review"),
    "sandbox": ("sandbox", sandbox_candidate, "sandbox-review"),
    "quota": ("quota", quota_candidate, "quota-review"),
    "dependencies": ("dependencies", dependencies_candidate, "dependencies-review"),
    "services": ("services", services_candidate, "services-review"),
    "publication": ("publication", publication_candidate, "publication-review"),
    "resume": ("resume", resume_candidate, "resume-review"),
    "ack": ("ack", ack_candidate, "ack-review"),
    "handoff": ("handoff", handoff_candidate, "handoff-review"),
    "delivery": ("delivery", delivery_candidate, "delivery-review"),
    "restart": ("restart", restart_candidate, "restart-review"),
    "drain": ("drain", drain_candidate, "drain-review"),
    "candidate": ("trajectory", candidate, "review"),
    "paired": ("paired", paired, "paired-review"),
    "priority": ("priority", priority_candidate, "priority-review"),
    "tenants": ("tenants", tenant_candidate, "tenants-review"),
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--changed")
    scope.add_argument("--repo", action="append", default=[], help="changed repository, repeatable")
    scope.add_argument("--upstream", action="append", choices=sorted(upstreams.TRUSTED), default=[])
    scope.add_argument("--comparison", type=Path, help="review supplied public branch comparison")
    parser.add_argument("--chip", choices=sorted(upstreams.FAMILIES))
    parser.add_argument("--task", choices=sorted(upstreams.TASKS))
    parser.add_argument("--inventory", action="store_true", help="include repository pins and scope")
    parser.add_argument("--archive", type=Path)
    group = parser.add_mutually_exclusive_group()
    for name in REVIEWS:
        group.add_argument("--" + name, dest="review", action="store_const", const=name)
    args = parser.parse_args()
    lock = read()
    selection = "baseline"
    if args.review:
        fixture, validate, selection = REVIEWS[args.review]
        record = read("examples/" + fixture + "-candidate.json")
        lock = validate(lock, record)
        sample = record["summary"]
    else:
        sample = read("examples/ray-cpu.json")
    public = upstreams.catalog()
    if args.comparison:
        record = json.loads(args.comparison.read_text(encoding="utf-8"))
        file_review = upstreams.comparison(public, record, args.chip)
        args.upstream = [record["repository"]]
    if (args.chip or args.task) and not args.upstream:
        parser.error("--chip and --task require --upstream")
    if args.upstream:
        changes = upstreams.impact(public, args.upstream, args.chip, args.task)
        if args.comparison:
            changes["file_review"] = file_review
        if changes["team_reviews"] or changes["components"]:
            result = plan(lock, repositories=changes["team_reviews"], components=changes["components"])
        else:
            # Monitoring and non-Ascend probes have their own checks, not a full stack replay.
            plan(lock)  # Still validate the private pins and pause policy.
            result = dict(release=False, repository_reviews=[], retest=[], blocked_by_pause=[])
        result["changed_repositories"] = changes["sources"]
        result["public_plan"] = changes
    else:
        result = plan(lock, args.changed, repositories=args.repo)
    if args.inventory or {"vllm-ascend", "vllm-ascend-dispatch-ab"}.intersection(result["repository_reviews"]):
        result["team_engine_evidence"] = engine_pair.validate(
            read("examples/engine-pair.json"), lock["repositories"])
    if args.inventory:
        result["repositories"] = inventory(lock)
        result["public_sources"] = public
        result["monitoring_forks"] = upstreams.OPS_FORKS
    if args.inventory or "RSI-Harness" in result["repository_reviews"]:
        result["sandbox_link"] = sandbox_link.evidence(lock["repositories"])
        result["scripted_harness"] = harness_receipt.validate(
            read("examples/harness.json"), lock["repositories"]["RSI-Harness"]["commit"])
    result["selection"] = selection
    for key in ("parity", "priority", "tenants", "drain", "restart", "delivery", "handoff", "ack", "resume", "publication", "services", "dependencies", "quota", "sandbox", "telemetry", "batching", "peer_monitor"):
        if key in sample:
            result["control" if key == "parity" else key] = sample[key]
    if "load_trial" in sample:
        result["load_trial"] = sample["load_trial"]["metrics"]
    if args.archive:
        require(args.archive.stat().st_size <= 4_000_000, "archive size")
        require(extract(lock, args.archive.read_bytes()) == sample, "archived summary mismatch")
    check(lock, sample)
    result["cpu"] = "archive verified" if args.archive else "summary checked offline"
    if args.upstream:
        result["cpu"] = "separate Ray evidence only: " + result["cpu"]
    print(json.dumps(result, indent=2))
