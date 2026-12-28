"""Synthetic CPU training and independent instance accounting with separate orders."""
from dataclasses import dataclass, asdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


@dataclass(frozen=True)
class Order:
    tenant: str
    number: str
    product: str
    volume: str
    device: str


HOST = Order("red", "vm-1", "self-managed", "disk-A", "cpu-A")
JOB = Order("blue", "train-1", "managed", "disk-B", "cpu-B")
CLOSEOUT_RECEIPTS = frozenset({"job", "device", "storage", "billing"})


def advance(weight, start, end):
    # Deterministic online gradient descent for the synthetic target y = 3x.
    for step in range(start, end):
        x = 1 + step % 3
        weight -= .05 * (weight * x - 3*x) * x
    return weight


def crash(directory):
    weight = advance(0., 0, 6)
    pending = directory / "writing"
    pending.write_text(json.dumps(dict(order=asdict(JOB), step=6, weight=weight)))
    pending.replace(directory / "checkpoint")
    print(json.dumps(dict(checkpoint=hashlib.sha256((directory/"checkpoint").read_bytes()).hexdigest(),
                          step=6)), flush=True)
    advance(weight, 6, 8)
    pending.write_text('{"partial":')
    print(json.dumps(dict(last_executed=8)), flush=True)
    os._exit(42)


def recover(order, payload, known, authorized):
    if order.product != "managed" or authorized is not True:
        raise PermissionError("no delegated training recovery")
    if hashlib.sha256(payload).hexdigest() != known["checkpoint"]:
        raise ValueError("checkpoint mismatch")
    data = json.loads(payload)
    if data["order"] != asdict(order) or data["step"] != known["step"]:
        raise ValueError("wrong volume, device, owner or step")
    return advance(data["weight"], data["step"], 12)


def _balance(order, records):
    if set(records) != CLOSEOUT_RECEIPTS or any(type(r) is not dict or r.get("order") != asdict(order)
                                                for r in records.values()):
        return "pending"
    job, device, disk, bill = [records[k] for k in ("job", "device", "storage", "billing")]
    if (job.get("state") != {"managed": "finished", "self-managed": "stopped"}[order.product]
            or device.get("state") != "released" or disk.get("state") != "retained"
            or not all(type(bill.get(k)) is int for k in ("compute", "storage", "network"))
            or type(device.get("network_due")) is not int or type(disk.get("due")) is not int
            or bill["compute"] != 0 or bill["storage"] != disk.get("due")
            or bill["network"] != device.get("network_due") or min(bill["storage"], bill["network"]) < 0):
        return "pending"
    return "matched"


def reconcile(order, records):
    """Only the isolated drill uses unbound rows. Never strip a run to balance them."""
    template = evidence(order)
    if set(records) != CLOSEOUT_RECEIPTS or any(
            type(row) is not dict or set(row) != set(template[key]) or row.get("scope") != "isolated_drill"
            for key, row in records.items()):
        return "pending"
    return _balance(order, records)


def reconcile_return(target, lease_basis, *, device=None, storage=None, billing=None,
                     assignment=None, network=None, volume=None, compute=None):
    """Only the audited return can supply job completion and the training basis."""
    from cut_review import fingerprint

    job = dict(order=target["order"], run=target["run"], state="finished", return_sha256=fingerprint(target))
    records = {k: v for k, v in (("device", device), ("storage", storage), ("billing", billing)) if v is not None}
    return reconcile_run(JOB, dict(records, job=job), target=target, lease_basis=lease_basis,
                         assignment=assignment, network=network, volume=volume, compute=compute)


def reconcile_run(order, records, *, target, assignment=None, network=None, volume=None,
                  lease_basis=None, compute=None):
    """Compare pre-verified allocation and provider evidence against an audited Ray return."""
    from alarm_review import require, same
    from compute_charges import review as review_compute
    from cut_review import fingerprint
    from network_charges import review as review_network
    from volume_charges import review as review_volume

    require(order.product == "managed" and target["order"] == asdict(order) and target["lease"] == "released"
            and all(type(target[k]) is int and target[k] > 0 for k in (
                "step", "epoch", "commit_ack_ns", "exit_and_free_observed_ns", "released_plan_start_ns"))
            and target["commit_ack_ns"] < target["exit_and_free_observed_ns"] < target["released_plan_start_ns"]
            and all(type(target[k]) is str and target[k].strip() for k in (
                "run", "boot", "event", "owner", "checkpoint_sha256", "order_sha256")), "incomplete return target")
    digest = fingerprint(target)
    scope = {k: target[k] for k in ("order", "run", "boot", "owner", "epoch")}
    identifiers = ("node_id", "device_id", "allocation_id")
    missing, conflicts = [], []
    job = dict(order=target["order"], run=target["run"], return_sha256=digest, state="finished")
    if "job" not in records:
        missing.append("job")
    elif records["job"] != job:
        conflicts.append("job")
    if assignment is None:
        missing.extend(["node_binding", "device_binding", "allocation_id"])
    elif (type(assignment) is not dict or set(assignment) != set(scope).union(identifiers)
          or not same(scope, {k: assignment[k] for k in scope})
          or not all(type(assignment[k]) is str and assignment[k].strip() for k in identifiers)):
        conflicts.append("assignment")

    receipt = records.get("device")
    if "device" not in records:
        missing.append("provider_release_receipt")
    elif type(receipt) is not dict:
        conflicts.append("provider_release_receipt")
    else:
        expected = dict(order=target["order"], run=target["run"], return_sha256=digest, state="released")
        if assignment is not None and "assignment" not in conflicts:
            expected.update({k: assignment[k] for k in identifiers})
        conflicts.extend(k for k, value in expected.items() if receipt.get(k) != value)
        if type(receipt.get("receipt_id")) is not str or not receipt["receipt_id"].strip():
            conflicts.append("receipt_id")
        if set(receipt) - set(expected).union(identifiers, ("receipt_id", "network_due")):
            conflicts.append("unexpected_fields")

    matched = not missing and not conflicts
    review = dict(target=target, return_sha256=digest, missing=missing, conflicts=conflicts,
                  receipt_id=receipt["receipt_id"] if matched else None,
                  physical_release=True if matched else None, decision="matched" if matched else "hold")
    charges = review_network(review, receipt, records.get("billing"), network)
    storage = review_volume(target, volume, records.get("storage"), records.get("billing"))
    cost = review_compute(review, receipt, lease_basis, compute, records.get("billing"))
    bound = (matched and charges["decision"] == storage["decision"] == cost["decision"] == "matched"
             and all(type(r) is dict and r.get("run") == target["run"] and "scope" not in r
                     for r in records.values()))
    return dict(status=_balance(order, records) if bound else "pending", device_review=review,
                network_review=charges, volume_review=storage, compute_review=cost,
                missing_receipts=sorted(CLOSEOUT_RECEIPTS - records.keys()))


def evidence(order):
    rows = dict(job=dict(state="finished" if order.product=="managed" else "stopped"),
                device=dict(state="released", network_due=2),
                storage=dict(state="retained", due=5),
                billing=dict(compute=0, storage=5, network=2))
    return {key: dict(row, order=asdict(order), scope="isolated_drill") for key, row in rows.items()}


def drill():
    with TemporaryDirectory() as name:
        proc = subprocess.run([sys.executable, "-B", __file__, "--interrupt", name],
                              timeout=10, capture_output=True, text=True)
        if proc.returncode != 42:
            raise RuntimeError("missing injected worker loss")
        known, trace = map(json.loads, proc.stdout.splitlines())
        weight = recover(JOB, (Path(name)/"checkpoint").read_bytes(), known, True)
        if weight != advance(0., 0, 12):
            raise ValueError("recovery divergence")
        rows = evidence(HOST)
        charges = rows.pop("billing")
        assert reconcile(HOST, rows) == "pending"
        rows["billing"] = charges
        assert reconcile(HOST, rows) == reconcile(JOB, evidence(JOB)) == "matched"
        return dict(restored=known["step"], finished=12, replayed=trace["last_executed"]-known["step"],
                    checkpoint=known["checkpoint"], tenant_vm="no_restart",
                    late_bill="pending_until_received", residual_units=charges["network"]+charges["storage"],
                    auto_promote=False)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--interrupt":
        crash(Path(sys.argv[2]))
    print(json.dumps(drill()))
