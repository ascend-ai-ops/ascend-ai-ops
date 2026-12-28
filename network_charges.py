"""Match one directional meter's independently reviewed windows to a scoped invoice."""


def _identifier(value):
    return type(value) is str and bool(value) and value == value.strip()


def _units(value):
    return type(value) is int and value >= 0


def compare_windows(expected, claimed, *, priced=True):
    """Half-open intervals on one clock. A path change cannot reset the meter."""
    fields = {"path", "start_ns", "end_ns", "bytes"}
    if priced:
        fields.add("due")
    ordered = []
    for rows in (expected, claimed):
        if type(rows) is not list or not rows:
            return ["missing_windows"]
        for row in rows:
            if (type(row) is not dict or set(row) != fields or not _identifier(row["path"])
                    or not all(_units(row[k]) for k in fields - {"path"})
                    or row["start_ns"] >= row["end_ns"]):
                return ["invalid_window"]
        series = sorted(rows, key=lambda row: row["start_ns"])
        if any(a["end_ns"] > b["start_ns"] for a, b in zip(series, series[1:])):
            return ["overlapping_windows"]
        ordered.append(series)
    left, right = ordered
    if len(left) != len(right):
        return ["window_count"]
    return sorted(k for k in fields if any(a[k] != b[k] for a, b in zip(left, right)))


def review(device_review, device, bill, network):
    """Network operations and billing supply a separately checked meter and tariff statement.

    The invoice cannot supply its own expected windows. No tariff is inferred from traffic.
    """
    target = device_review["target"]
    released = device_review["decision"] == "matched"
    allocation = device["allocation_id"] if released else None
    scope = dict(order=target["order"], run=target["run"], allocation_id=allocation,
                 return_sha256=device_review["return_sha256"])
    missing, conflicts = [], []
    if not released:
        missing.append("bound_device_release")
    if not released or "network_due" not in device:
        missing.append("device_network_due")
    if network is None:
        missing.extend(["network_element_path", "meter_clock_and_windows", "metered_bytes", "approved_tariff"])
    receipt = bill.get("network_receipt") if type(bill) is dict else None
    if receipt is None:
        missing.append("network_charge_receipt")
    if bill is not None and (type(bill) is not dict or bill.get("order") != scope["order"]
                             or bill.get("run") != scope["run"]
                             or set(bill) - {"order", "run", "compute", "compute_receipt", "storage", "storage_receipt_sha256",
                                              "network", "network_receipt"}):
        conflicts.append("billing_scope")

    identities = ("meter_id", "clock_id", "tariff_id")
    fields = set(scope).union(identities, {"windows"})
    for name, record, keys in (("statement", network, fields), ("receipt", receipt, fields | {"receipt_id"})):
        if record is None:
            continue
        if (type(record) is not dict or set(record) != keys
                or any(record[k] != v for k, v in scope.items() if v is not None)
                or not all(_identifier(record[k]) for k in (*identities, "allocation_id"))
                or (name == "receipt" and not _identifier(record["receipt_id"]))):
            conflicts.append(name + "_binding")
    total = None
    if network is not None and receipt is not None and not conflicts:
        conflicts.extend(k for k in (*identities, "allocation_id") if receipt[k] != network[k])
        conflicts.extend(compare_windows(network["windows"], receipt["windows"]))
        if not conflicts:
            total = sum(row["due"] for row in network["windows"])
            if (not _units(bill.get("network")) or bill["network"] != total
                    or (released and "network_due" in device
                        and (not _units(device["network_due"]) or device["network_due"] != total))):
                conflicts.append("network_total")
    result = dict(run=scope["run"], return_sha256=scope["return_sha256"], allocation_id=allocation,
                  missing=missing, conflicts=conflicts, receipt_id=None,
                  metered_bytes=None, network_due=None, decision="hold")
    if not missing and not conflicts:
        result.update(receipt_id=receipt["receipt_id"], meter_id=network["meter_id"],
                      clock_id=network["clock_id"], tariff_id=network["tariff_id"],
                      windows=sorted(network["windows"], key=lambda row: row["start_ns"]),
                      metered_bytes=sum(w["bytes"] for w in network["windows"]),
                      network_due=total, decision="matched")
    return result
