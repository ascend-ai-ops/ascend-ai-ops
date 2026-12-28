"""Connect a held checkpoint to an independent, read-only CPU replacement review."""
import json

from checkpoint_retention import delivery_reference, subject
from receipt_questions import RECOVERY_RUN
from recovery_fence import decide, fingerprint, packed
from recovery_orders import read_pinned
from recovery_review import audit
from restart_review import require, same
from site_cost import audit as audit_jobs

RUN = "51321754395"
REVISION = "02e4ac1c08007b6be5d1ef0bb2caf48713c09b22"
PINS = {
    "journey": "5d72c004d0f47530f64546f3bd6e2e20d47e357345c9157ad4477a8848147d3b",
    "candidate-1": "4cfa4d39adccc37c0ead21084a552f42035bdaa77b9cde04d47a1c99a979c0c1",
    "candidate-2": "1fb0242d231a63794ab87d2c1f69729eba257c7422a455ca052ae1eafda7ac37",
    "replacement": "1566fbafaccce6ba09e146d4a48a06a34c204872ea79f338909fd509795c4249",
    "cost": "c7bb88598b9203576955e362a9a1bbd3ab4c122f5039c8815fb846c57ea0b177",
}


def calibration_changes(source, cpu):
    """Describe only the updates observed. The caller checks coverage and eligibility."""
    changed = {k: [] for k in ("model", "adam", "rng", "version", "exact_matches", "expected_reward")}
    for step, (want, got) in enumerate(zip(source["calibration"], cpu["calibration"]), 1):
        for key in ("adam", "rng"):
            if not same(want[key], got[key]):
                changed[key].append(step)
        for key, value in want["reference"].items():
            if not same(value, got["reference"][key]):
                changed["model" if key == "digest" else key].append(step)
    runtime = [k for k in source if k not in ("cpu", "calibration") and not same(source[k], cpu[k])]
    return changed, runtime


def candidate_decision(source, site, job):
    """Explain the full four-update contract and check the actual artifact download gate."""
    cpu = site["cpu"]
    changed, runtime = calibration_changes(source, cpu)
    eligible = not runtime and not any(changed.values())
    require(eligible is site["eligible"] is job["downloaded"], "calibration or download differs")
    return dict(slot=site["slot"], site=site["site"], cpu=cpu["cpu"], runtime_changes=runtime,
                changed_steps=changed, eligible=eligible, job=job["job"], replica_downloaded=job["downloaded"],
                build_s=job["build_s"], select_s=job["select_s"])


def replay_authority(source, report, checked):
    """Apply the dispatcher's receipt rules in destination clock order, without opening a DB."""
    expected = fingerprint([{k: v for k, v in proof.items() if k != "binding"} for proof in source["proofs"]])
    outputs = {fingerprint(o["answer"]): o for o in report["outputs"]}
    active = owner = final = None
    claims, batches, rejected = {}, {}, []
    for n, event in enumerate(report["trail"], 1):
        op, ticket = event["op"], event["ticket"]
        if op in ("grant", "revoke"):
            active = packed(ticket) if ticket else None
            owner = None
            continue
        answer = output = None
        if op == "submit":
            output = outputs.get(event["result"])
            require(output and output["end"] < event["at"], "result unavailable at submission")
            answer = output["answer"]
        status = decide(ticket, event["instance"], event["mounted"], answer, expected=expected,
                        active=active, owner=owner, done=final, now=event["at"])
        require(status == event["status"], "different replacement decision")
        if status == "claimed":
            owner = event["instance"]
            claims[ticket["version"]] = event
        elif status == "verified":
            final = event["result"]
        else:
            denial = dict(record=n, operation=op, ticket_version=ticket["version"],
                          authority_version=event["version"], reason=status)
            if status == "wrong-volume":
                denial.update(mounted=event["mounted"], authorized=ticket["volume"])
            rejected.append(denial)

        # Count a computation once, at its first submission under its own ticket.
        version = ticket["version"]
        if not output or version in batches or answer["challenge"] != ticket["challenge"]:
            continue
        claim = claims.get(version)
        require(claim and claim["instance"] == output["instance"] == event["instance"]
                and claim["mounted"] == event["mounted"] == ticket["volume"]
                and claim["at"] < output["start"] and fingerprint(answer["proofs"]) == expected,
                "unbound recovery computation")
        batches[version] = dict(version=version, volume=ticket["volume"], worker=event["instance"],
                                compute_ns=output["end"]-output["start"], submitted_at_version=event["version"],
                                status=status)

    rollback = report["rollback"]
    accepted = [b for b in batches.values() if b["status"] == "verified"]
    require(len(batches) == checked["computed_batches"] and len(rejected) == checked["rejected"]
            and len(accepted) == checked["accepted_batches"] == 1 and final == rollback["result"]
            and rollback["instance"] == accepted[0]["worker"] and checked["blocked_rollback"] == 1,
            "different accepted batch or rollback")
    return dict(batches=list(batches.values()), rejected=rejected, accepted_version=accepted[0]["version"],
                rollback=dict(reason=rollback["rejected"], snapshot=rollback["snapshot"],
                              confirmed=rollback["confirmed"], result=final))


def reconcile(target, evidence):
    raw = evidence["journey"]
    source, report, jobs = (json.loads(evidence[k]) for k in ("journey", "replacement", "cost"))
    sites = [json.loads(evidence[f"candidate-{i}"]) for i in (1, 2)]
    checked = audit(raw, report, REVISION, RUN, PINS["journey"], report["origin"], sites)
    costs = audit_jobs(jobs, REVISION, RUN, sites)
    delivery = delivery_reference(target, source)
    lines = source["journey"]["lines"]
    units = sum(r["units"] for r in source["receiver"]["events"])
    require(delivery["verified_by_round"][-1] == checked["checkpoints"] == len(lines)
            and not delivery["replay_added"] and units == sum(r["units"] for r in lines)
            and checked["release"] is costs["release"] is False, "unsettled replacement source")
    candidates = [candidate_decision(source["replay_cpu"], site, job)
                  for site, job in zip(sites, costs["sites"])]
    selected, = [c for c in candidates if c["replica_downloaded"]]
    require(selected["site"] == report["site"], "download and recovery on different sites")
    return dict(status="verified_github_cpu_drill", source_cpu=source["replay_cpu"]["cpu"],
                source_boot=report["origin"], checkpoint_steps=[r["step"] for r in lines],
                source_net_units=units, replay_added=delivery["replay_added"], candidates=candidates,
                selected_slot=selected["slot"], volumes=list(report["replicas"]),
                logical_bytes_per_volume=delivery["received_bytes"], authority=replay_authority(source, report, checked),
                independent_review_job=jobs["jobs"][-1]["id"], release=False)


def review(resources):
    target = subject(resources)
    recovery = resources["checkpoint_budget_recovery"]
    order, prior = recovery["order"], recovery["reference"]
    contract = resources["contract"]
    bindings = resources["resource_closeout"]["unverified_bindings"]
    retry = resources["checkpoint_retry_budget"]["order"]
    require(same(target, resources["checkpoint_retention"]["subject"])
            and all(order[k] == retry[k] == target[k] for k in ("run", "step", "volume"))
            and order["decision"] == "hold" and order["redispatch"] is order["release_reservation"] is False
            and prior["status"] == "verified_single_host_simulation" and prior["source"]["run"] == RECOVERY_RUN
            and prior["release"] is False and prior["held_bytes"] == 0 and prior["restore"]["repeat_rejected"]
            and len({RUN, RECOVERY_RUN, target["run"].split("-")[0]}) == 3, "unbound replacement request")
    storage = resources["checkpoint_retention"]["contract_storage"]
    missing = list(dict.fromkeys(bindings[contract["device"]] + retry["missing"] + storage["missing"]))
    missing.extend(["replacement_lease", "target_calibration", "migration_authority"])
    current = dict(run=target["run"], step=target["step"], device=contract["device"], volume=target["volume"],
                   original_lease=resources["placement"]["training_return"]["lease"], selected_site=None,
                   decision=order["decision"], download=False, migrate=False, missing=missing)
    reference = dict(source=dict(run=RUN, revision=REVISION, sha256=PINS.copy()))
    try:
        reference.update(reconcile(target, read_pinned(RUN, PINS)))
    except (FileNotFoundError, ValueError) as error:
        reference.update(status="unverified", reason="missing" if isinstance(error, FileNotFoundError) else str(error))
        action = "verify_checkpoint_replacement_archive"
    else:
        declined = any(not c["eligible"] for c in reference["candidates"])
        action = "review_checkpoint_candidate_exhaustion" if declined else "await_site_receipts"
    return dict(order=current, reference=reference, next_action=action)
