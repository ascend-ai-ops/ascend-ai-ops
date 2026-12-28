"""Reconcile a fixed checkpoint inventory over one independently attested retention interval."""
import re

from alarm_review import require, same
from cut_review import fingerprint


def identifier(value):
    return type(value) is str and bool(value) and value == value.strip()


def inventory(published, readback):
    """Match immutable objects, including the storage generation, before counting bytes."""
    fields = {"object_id", "owner", "epoch", "storage_epoch", "step", "checkpoint_sha256", "bytes"}
    indexes = []
    for rows in (published, readback):
        require(type(rows) is list and rows, "missing_inventory")
        index = {}
        for row in rows:
            require(type(row) is dict and set(row) == fields
                    and identifier(row["object_id"]) and identifier(row["owner"])
                    and type(row["checkpoint_sha256"]) is str
                    and re.fullmatch("[0-9a-f]{64}", row["checkpoint_sha256"])
                    and all(type(row[k]) is int and row[k] > 0 for k in ("step", "epoch", "storage_epoch", "bytes")),
                    "invalid_object")
            require(row["object_id"] not in index, "duplicate_object")
            index[row["object_id"]] = row
        indexes.append(index)
    require(indexes[0] == indexes[1], "inventory_mismatch")
    return sorted(published, key=lambda row: (row["step"], row["object_id"]))


def retained(target, statement, disk):
    """The operator's approved catalog and interval are independent of the provider receipt."""
    scope = dict(order=target["order"], run=target["run"], return_sha256=fingerprint(target),
                 volume=target["order"]["volume"])
    ids = {"volume_id", "mount_id", "filesystem_id", "clock_id"}
    fields = set(scope) | ids | {"catalog_generation", "start_ns", "end_ns", "objects"}
    pricing = {"tariff_id", "due"}
    require(type(statement) is dict and set(statement) - pricing == fields
            and all(statement[k] == v for k, v in scope.items())
            and all(identifier(statement[k]) for k in ids)
            and type(statement["catalog_generation"]) is int and statement["catalog_generation"] > 0
            and type(statement["start_ns"]) is type(statement["end_ns"]) is int
            and 0 <= statement["start_ns"] < statement["end_ns"], "retention_statement")
    require(type(disk) is dict and set(disk) - pricing == fields | {"state", "receipt_id", "retained_bytes"}
            and disk["state"] == "retained" and identifier(disk["receipt_id"]), "retention_receipt")
    for key in sorted(fields - {"objects"}):
        require(same(statement[key], disk[key]), key)
    objects = inventory(statement["objects"], disk["objects"])
    final = objects[-1]
    require(all(final[k] == target[k] for k in ("owner", "step", "epoch", "checkpoint_sha256"))
            and sum(row["step"] == target["step"] for row in objects) == 1, "final_checkpoint")
    size = sum(row["bytes"] for row in objects)
    require(type(disk["retained_bytes"]) is int and disk["retained_bytes"] == size, "retained_bytes")
    return dict(receipt_id=disk["receipt_id"], volume_id=disk["volume_id"], mount_id=disk["mount_id"],
                filesystem_id=disk["filesystem_id"], catalog_generation=disk["catalog_generation"],
                clock_id=disk["clock_id"], start_ns=disk["start_ns"], end_ns=disk["end_ns"],
                inventory_sha256=fingerprint(objects), object_count=len(objects), retained_bytes=size,
                logical_byte_ns=size * (disk["end_ns"] - disk["start_ns"]))


def review(target, statement, disk, bill):
    missing, conflicts = [], []
    result = dict(run=target["run"], volume=target["order"]["volume"], return_sha256=fingerprint(target),
                  retained_bytes=None, storage_due=None, missing=missing, conflicts=conflicts, decision="hold")
    if statement is None:
        missing.extend(["volume_binding", "mount_binding", "filesystem_identity", "published_inventory",
                        "retention_interval", "approved_storage_tariff"])
    if disk is None:
        missing.append("retention_receipt")
    if type(bill) is not dict or "storage_receipt_sha256" not in bill:
        missing.append("storage_charge_binding")
    if statement is None or disk is None:
        return result
    try:
        result.update(retained(target, statement, disk))
    except ValueError as error:
        conflicts.append(str(error))
        return result
    # Preserve a verified retention fact even when the charge is disputed or absent.
    due = statement.get("due")
    if any("tariff_id" not in row or "due" not in row for row in (statement, disk)):
        missing.append("storage_pricing")
    elif not identifier(statement["tariff_id"]) or disk["tariff_id"] != statement["tariff_id"]:
        conflicts.append("tariff_id")
    elif type(due) is not int or due < 0 or type(disk["due"]) is not int or disk["due"] != due:
        conflicts.append("storage_due")
    elif not missing:
        if (bill.get("order") != target["order"] or bill.get("run") != target["run"]
                or bill["storage_receipt_sha256"] != fingerprint(disk)
                or type(bill.get("storage")) is not int or bill["storage"] != due):
            conflicts.append("storage_charge_binding")
        else:
            result.update(tariff_id=statement["tariff_id"], storage_due=due, decision="matched")
    return result
