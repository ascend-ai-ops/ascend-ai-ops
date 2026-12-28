"""Separate a released trainer's local readback from retained, deliverable storage."""
from alarm_review import require, same
from journey_ledger import binding, consistent
from journey_review import ARCHIVE_REVISION, ARCHIVE_RUN, ARCHIVE_SHA256, independent


def subject(resources):
    """Bind storage to the final metered step and the lease that committed it."""
    source, contract = resources["source"], resources["contract"]
    training = resources["training_review"]
    final = training["charges"][-1]
    returned = resources["placement"]["training_return"]
    candidate, = resources["placement"]["candidates"]
    require(training["run"] == source["run"] == candidate["run"]
            and training["tenant"] == contract["tenant"] == candidate["tenant"]
            and training["project"] == contract["number"] == candidate["order"]
            and training["status"] == "matched" and returned["lease"] == "released"
            and final["event"] == resources["resource_closeout"]["final_event"]
            and all(final[k] == returned[k] for k in ("step", "owner", "epoch", "checkpoint_sha256")),
            "unbound checkpoint or training lease")
    return dict(tenant=training["tenant"], project=training["project"], run=source["run"],
                boot=source["boot"], volume=contract["volume"], step=final["step"], event=final["event"],
                owner=final["owner"], epoch=final["epoch"], checkpoint_sha256=final["checkpoint_sha256"])


def compare_runs(baseline, current):
    """Both inputs already passed their own delivery audit. Never merge their receipts."""
    other = baseline["checkpoint_retention"]["subject"]
    target = current["checkpoint_retention"]["subject"]
    require(other["run"] != target["run"], "same run used as independent checkpoint comparison")
    prior = {r["step"]: r["checkpoint_sha256"] for r in baseline["training_review"]["charges"]}
    equal = [r["step"] for r in current["training_review"]["charges"]
             if prior.get(r["step"]) == r["checkpoint_sha256"]]
    differences = [k for k in target if target[k] != other[k]]
    return dict(other_run=other["run"], other_owner=other["owner"], matching_digest_steps=equal,
                same_contract=same(baseline["contract"], current["contract"]),
                different_fields=differences, reuse="reject_foreign_run")


def readback(order, resources, target):
    # outage_review already checked all committed states against order_compat.source.
    # These are historical observations, not checkpoint bytes in the JSON export.
    machine = order["state_audit"]["machine"]
    committed = order["state_audit"]["committed"]
    final = committed[-1]
    trial = order["canary"][-1]
    returned = resources["placement"]["training_return"]
    meter, = [row for row in order["order"]["meter"] if row["line"]["event"] == target["event"]]
    line = meter["line"]
    require(order["order"]["run"] == line["run"] == target["run"] and machine["boot"] == target["boot"]
            and order["commit"] == resources["source"]["revision"]
            and order["order"]["contract"] == resources["contract"]
            and line["tenant"] == target["tenant"] and line["order"] == target["project"]
            and line["owner"] == target["owner"] == trial["owner"] and meter["epoch"] == target["epoch"]
            and line["step"] == final["step"] == target["step"] == trial["step"]
            and final["digest"] == trial["chosen"] == target["checkpoint_sha256"]
            and trial["source"] == committed[-2]["digest"]
            and trial["committed_at"] == returned["commit_ack_ns"] < returned["exit_and_free_observed_ns"]
            and same(final["state"], machine["baseline"][-1])
            and same(final["state"]["reference"], order["restored"]) and same(order["restored"], order["reference"]),
            "unbound final checkpoint readback")
    return dict(scope="temporary_control_db", verified_steps=[r["step"] for r in committed],
                prior_step=committed[-2]["step"], restore_method=trial["method"],
                commit_ack_ns=trial["committed_at"], final_state=final["state"],
                next_step_verified=None)


def delivery_reference(target, data):
    """Check the receiver's copy under its own run and review round, never as disk-B."""
    flow = data["journey"]
    require(data["run"] != target["run"].split("-")[0] and data["release"] is False,
            "not an independent delivery")
    verified = []
    for challenge, proofs in zip(flow["challenges"], (flow["first_restore"], data["proofs"])):
        accepted = []
        for line, copy, proof in zip(flow["lines"], flow["orders"], proofs):
            require(line["tenant"] == target["tenant"] and line["order"] == target["project"]
                    and same(proof["binding"], binding(line, challenge)), "wrong receiver or review round")
            if consistent(line, copy, proof):
                accepted.append(line["event"])
        verified.append(accepted)
    received, first, clean, replay = flow["stages"][-4:]
    require(all(stage["books"]["verified"]["posted"] == checked
                for stage, checked in zip((first, clean), verified))
            and not replay["books"]["verified"]["added"], "unreconciled recovery credit")
    held = [p for p in flow["first_restore"] if p["binding"]["event"] not in verified[0]]
    return dict(status="verified_behavior_only", published=len(received["books"]["published"]["posted"]),
                received_bytes=sum(r["stored"]["size"] for r in flow["orders"]),
                source_retention_byte_ns=flow["retention_byte_ns"],
                verified_at_receipt=len(received["books"]["verified"]["posted"]),
                verified_by_round=[len(events) for events in verified],
                first_round_held=[dict(step=p["step"], failed_fields=[k for k, ok in p["fields"].items() if not ok])
                                  for p in held],
                replay_added=len(replay["books"]["verified"]["added"]), release=data["release"])


def review(order, resources):
    """Only the unresolved storage branch reaches this check. No external write is authorized."""
    target = subject(resources)
    local = readback(order, resources, target)
    closeout = resources["resource_closeout"]
    candidate, = resources["placement"]["candidates"]
    storage = candidate["dependencies"]["storage"]
    missing = closeout["unverified_bindings"][target["volume"]]
    require(storage["training_volume"] == target["volume"] and storage["unverified"] == missing
            and resources["host"]["mapping"] == "unverified" and "storage" in closeout["missing_receipts"]
            and closeout["status"] == "pending", "inconsistent storage closeout")
    volume = dict(root_type=storage["root_type"], root_block_link=storage["root_block_link"],
                  missing=[*missing, "retention_receipt"], retained_bytes=None, storage_due=None)
    return dict(subject=target, local_readback=local, contract_storage=volume,
                tenant_recovery="unverified", decision="hold")


def review_delivery(retention):
    """Pass the exact reviewed snapshot on to route selection without reopening it."""
    reference = dict(source=dict(run=ARCHIVE_RUN, revision=ARCHIVE_REVISION, sha256=ARCHIVE_SHA256))
    try:
        data = independent()
        reference.update(delivery_reference(retention["subject"], data))
    except (FileNotFoundError, ValueError) as error:
        reference.update(status="unverified", reason="missing" if isinstance(error, FileNotFoundError) else str(error))
        return reference, None
    return reference, data
