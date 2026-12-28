"""Reconcile interrupted publication against a fresh reader and the file meter."""
import json

from alarm_review import require, same
from checkpoint_retention import subject
from cut_review import fingerprint
from file_review import audit
from order_slot_reclaim import PIN as RECLAIM_PIN, RUN as RECLAIM_RUN
from placement_handoff import continuation
from publication_bill import reconcile
from recovery_orders import read_pinned
from volume_charges import inventory

RUN = "51291429807"
REV = "05feec8c5f254fd8d7df6f86ece6be5133e1b7e7"
PIN = "38fc4f93eb7c79fd78e8eabd0f2337772e4bd9a306f670f690ebb6c4b17241a0"


def storage_handoff(order, resources):
    target = subject(resources)
    previous = resources["slot_reclaim"]
    job, proof = previous["order"], previous["reference"]
    retention = resources["checkpoint_retention"]
    storage = retention["contract_storage"]
    version = resources["checkpoint_object_version"]["order"]
    closeout = resources["resource_closeout"]
    require(same(target, retention["subject"]) and target["run"] == job["run"] == order["order"]["run"]
            and target["step"] == job["completed_step"] == job["customer_units"]
            and target["checkpoint_sha256"] == order["state_audit"]["committed"][-1]["digest"]
            and job["credited_event"] == resources["training_review"]["adjustment"]["replacement_event"]
            and proof["source"]["run"] == RECLAIM_RUN and proof["source"]["archive_sha256"] == RECLAIM_PIN
            and proof["status"] == "verified_isolated_cpu_replay" and proof["release"] is False
            and resources["read_only"] is True and job["issue_lease"] is False,
            "unbound checkpoint after training handoff")
    require(all(version[k] == target[k] for k in ("run", "volume", "step"))
            and job["decision"] == version["decision"] == retention["decision"] == "hold"
            and version["download"] is version["resume"] is False and version["generation"] is None
            and closeout["status"] == "pending" and "storage" in closeout["missing_receipts"]
            and storage["retained_bytes"] is storage["storage_due"] is None,
            "unexpected storage authority or receipt")
    meter = {r["line"]["event"]: r for r in order["order"]["meter"]}
    unbound = []
    for charge in resources["training_review"]["charges"]:
        entry = meter[charge["event"]]
        require(entry["epoch"] == charge["epoch"] and entry["line"]["run"] == target["run"]
                and all(entry["line"][k] == charge[k] for k in ("owner", "step", "units")),
                "unrelated local charge")
        if not entry.get("name") or type(entry.get("storage")) is not int:
            unbound.append(charge["event"])
    return dict(query=target, action="request_bound_publication_receipt", missing=version["missing"],
                charges_without_file_or_storage_epoch=unbound,
                retained_bytes=storage["retained_bytes"], storage_due=storage["storage_due"],
                tenant_recovery=retention["tenant_recovery"], decision=version["decision"])


def interrupted(row, following):
    # Choose from the reader at the last observed milestone, before consulting the next writer.
    milestone, visible = row["events"][-1]
    plan = continuation([(step, digest) for step, digest, _, _ in visible], row["step"])
    source = visible[-1][3]
    require(visible == row["visible"] and plan["prepared_committed"] == (source == row["name"])
            and plan["next_step"] == following["step"] and plan["source_sha256"] == following["source"]
            and following["events"][0][1] == visible, "replacement used a different checkpoint")
    return dict(last_milestone=milestone, visible_object=source, next_writer=following["owner"], **plan)


def retained_inventory(data):
    """Join by object name. A discarded retry can have the same step, digest and size."""
    sizes = {row["name"]: row["size"] for row in data["rows"]}
    published = [dict(object_id=name, owner=owner, epoch=epoch, storage_epoch=storage,
                      step=step, checkpoint_sha256=digest, bytes=sizes[name])
                 for name, owner, epoch, storage, step, digest, state in data["attempts"] if state == "live"]
    meter = {r["name"]: r for r in data["meter"] if r["line"]["units"] == 1}
    reader = []
    for step, digest, size, name in data["rows"][-1]["visible"]:
        row = meter[name]
        reader.append(dict(object_id=name, owner=row["line"]["owner"], epoch=row["epoch"],
                           storage_epoch=row["storage"], step=step, checkpoint_sha256=digest, bytes=size))
    objects = inventory(published, reader)
    content = {(r["step"], r["checkpoint_sha256"], r["bytes"]) for r in objects}
    excluded = [r["name"] for r in data["rows"] if r["action"] == "removed"
                and (r["step"], r["digest"], r["size"]) in content]
    return dict(objects=objects, excluded_same_content=excluded)


def replay(data, resources, target):
    summary = audit(data, REV, RUN)
    meter = data["meter"]
    status = reconcile(RUN, data["steps"], data["leases"], data["attempts"], meter)
    require(status == data["settled"] == "matched" and summary["release"] is False
            and data["run"] != target["run"].split("-")[0]
            and all((r["line"]["tenant"], r["line"]["order"]) == (target["tenant"], target["project"])
                    for r in meter), "invalid file invoice or comparison scope")
    charges = {r["name"]: r["line"] for r in meter if r["line"]["units"] == 1}
    reversals = {r["name"]: r["line"] for r in meter if r["line"]["units"] == -1}
    local = {c["step"]: c["checkpoint_sha256"] for c in resources["training_review"]["charges"]}
    attempts, recoveries, matching = {}, {}, []
    for i, (witness, row) in enumerate(zip(data["attempts"], data["rows"])):
        name, owner, compute, storage, step, digest, state = witness
        charge, reversal = charges[name], reversals.get(name)
        published = any(entry == [step, digest, row["size"], name] for entry in row["visible"])
        require(published == (state == "live") == (reversal is None)
                and (published or reversal["reverses"] == charge["event"]), "unbound publication charge")
        if digest == local.get(step):
            matching.append(step)
        attempts[row["case"]] = dict(step=step, object_id=name, owner=owner, compute_epoch=compute,
                                     storage_epoch=storage, published=published, action=row["action"],
                                     final_reply=row["events"][-1][0] if row["exit"] == 0 else None,
                                     charge=charge["event"], reversal=reversal["event"] if reversal else None)
        if row["exit"] != 0:
            recoveries[row["case"]] = interrupted(row, data["rows"][i+1])
    _, mib, inodes, _ = data["rows"][-1]["retained"]
    retained = retained_inventory(data)
    require(summary["bytes_written"] == summary["bytes_removed"] + summary["bytes_retained"]
            and sum(r["bytes"] for r in retained["objects"]) == summary["bytes_retained"]
            and summary["published"] == summary["net_units"] == inodes == len(data["proofs"]),
            "unreconciled retained files")
    return dict(status="verified_isolated_cpu_replay", attempts=attempts, interrupted=recoveries,
                retained_inventory=retained,
                restore_and_next_step_verified=[p["step"] for p in data["proofs"]],
                logical_bytes_written=summary["bytes_written"], logical_bytes_removed=summary["bytes_removed"],
                logical_bytes_retained=summary["bytes_retained"], retained_mib=mib, retained_inodes=inodes,
                simulated_meter=dict(source="in_memory", status=status, charges=len(charges), reversals=len(reversals),
                                     net_units=summary["net_units"]),
                comparison=dict(matching_digest_steps=sorted(set(matching)), matching_attempts=len(matching),
                                unmatched_steps=sorted(set(local)-set(matching)), reuse="reject_foreign_run"))


def volume_handoff(resources):
    """Pass the actual outstanding checkpoint query and a separate, unpriced control."""
    closeout = resources["resource_closeout"]
    storage, volume = closeout["storage_review"], closeout["volume_review"]
    target = subject(resources)
    device = closeout["device_review"]
    local = resources["checkpoint_retention"]["local_readback"]
    candidate, = resources["placement"]["candidates"]
    disk = candidate["dependencies"]["storage"]
    require(same(target, storage["query"]) and volume["volume"] == target["volume"] == disk["training_volume"]
            and volume["run"] == target["run"] and volume["return_sha256"] == device["return_sha256"]
            and all(target[k] == device["target"][k] for k in ("boot", "event", "step", "owner", "epoch",
                                                              "checkpoint_sha256"))
            and disk["unverified"] == closeout["unverified_bindings"][target["volume"]]
            and target["step"] == local["verified_steps"][-1] and resources["read_only"] is True,
            "unbound storage inquiry")
    proof = resources["checkpoint_publication"]["reference"]
    retained = proof["retained_inventory"]
    require(proof["source"] == dict(run=RUN, revision=REV, archive_sha256=PIN)
            and proof["status"] == "verified_isolated_cpu_replay" and proof["release"] is False
            and target["run"].split("-")[0] != RUN
            and [r["step"] for r in retained["objects"]] == proof["restore_and_next_step_verified"],
            "unrelated retained inventory")
    reference = dict(source=proof["source"], inventory_sha256=fingerprint(retained["objects"]),
                     retained_objects=len(retained["objects"]), logical_bytes=proof["logical_bytes_retained"],
                     excluded_same_content=len(retained["excluded_same_content"]), storage_due=None, release=False)
    return dict(query_sha256=fingerprint(target), local_readback=local["scope"],
                missing_publication_events=storage["charges_without_file_or_storage_epoch"], reference=reference)


def review(order, resources):
    storage = storage_handoff(order, resources)
    target = storage["query"]
    version = resources["checkpoint_object_version"]["order"]
    current = dict(run=target["run"], volume=target["volume"], step=target["step"],
                   local_scope=resources["checkpoint_retention"]["local_readback"]["scope"],
                   decision=storage["decision"], download=version["download"], resume=version["resume"])
    reference = dict(source=dict(run=RUN, revision=REV, archive_sha256=PIN), release=False)
    try:
        raw = read_pinned(RUN, {"file-report": PIN})["file-report"]
        reference.update(replay(json.loads(raw), resources, target))
    except (FileNotFoundError, ValueError) as error:
        reference.update(status="unverified", reason="missing" if isinstance(error, FileNotFoundError) else str(error))
        action = "verify_checkpoint_publication_archive"
    else:
        action = "review_publication_restart"
    return dict(order=current, reference=reference, next_action=action), storage
