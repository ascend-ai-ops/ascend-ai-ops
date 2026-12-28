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


def reconcile(order, records):
    if set(records) != CLOSEOUT_RECEIPTS or any(r.get("order") != asdict(order) for r in records.values()):
        return "pending"
    job, device, disk, bill = [records[k] for k in ("job", "device", "storage", "billing")]
    if (job.get("state") != {"managed": "finished", "self-managed": "stopped"}[order.product]
            or device.get("state") != "released" or disk.get("state") != "retained"
            or not all(type(bill.get(k)) is int for k in ("compute", "storage", "network"))
            or bill["compute"] != 0 or bill["storage"] != disk.get("due")
            or bill["network"] != device.get("network_due") or min(bill["storage"], bill["network"]) < 0):
        return "pending"
    return "matched"


def evidence(order):
    rows = dict(job=dict(state="finished" if order.product=="managed" else "stopped"),
                device=dict(state="released", network_due=2),
                storage=dict(state="retained", due=5),
                billing=dict(compute=0, storage=5, network=2))
    return {key: dict(row, order=asdict(order)) for key, row in rows.items()}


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
