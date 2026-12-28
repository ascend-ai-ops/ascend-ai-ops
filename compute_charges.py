"""Keep Ray lease observations, accepted progress and provider stop receipts distinct."""
from alarm_review import require, same
from cut_review import fingerprint
from inference_receipt import batch_usage, complete_batches


def lease_basis(order, training, target):
    """Bound issue and close by the adjacent observations in pool_live, on one boot."""
    first, _, exited, second, returned = order["states"]
    marks = {e["name"]: e["at"] for e in order["order"]["events"]}
    moving, = [c["due"] for c in order["primary_checks"] if c["phase"] == "moving"]
    old, new = order["leases"]
    spans = []
    for lease, active, opened, stopped, closed in (
            (old, first, marks["open"], exited, moving),
            (new, second, marks["resumed"], returned, target["released_plan_start_ns"])):
        owner, epoch, state = lease
        require(state == "released" and active["owner"] == stopped["owner"] == owner
                and active["alive"] is True and stopped["alive"] is False
                and active["at"] < opened < stopped["at"] < closed, "unbound trainer interval")
        charges = [c for c in training["charges"] if (c["owner"], c["epoch"]) == (owner, epoch)]
        spans.append(dict(owner=owner, epoch=epoch, events=[c["event"] for c in charges],
                          net_units=sum(c["units"] for c in charges),
                          issue_bounds_ns=[active["at"], opened], close_bounds_ns=[stopped["at"], closed],
                          lease_duration_bounds_ns=[stopped["at"] - opened, closed - active["at"]]))
    adjust = training["adjustment"]
    attempt = order["inflight"]["attempt"]
    stop = order["inflight"]["intake"]["durable"]
    require(old[:2] == [adjust["owner"], adjust["epoch"]] and new[:2] == [target["owner"], target["epoch"]]
            and marks["open"] < stop < attempt["start"] < attempt["finish"] < exited["at"]
            and attempt["status"] == adjust["write_status"] == "denied"
            and moving < second["at"] < marks["resumed"] < adjust["replacement_committed_at_ns"]
            < target["commit_ack_ns"] < returned["at"] == target["exit_and_free_observed_ns"]
            and adjust["original_net_units"] == 0 and sum(s["net_units"] for s in spans) == training["net_units"],
            "inconsistent compute handover")
    visits = [i for i, row in enumerate(order["order"]["meter"], 1)
              if row["line"]["event"] == adjust["reversal_event"]]
    return dict(return_sha256=fingerprint(target), meter_sha256=fingerprint(order["order"]["meter"]),
                leases=spans, stop_durable_ns=stop, denied_attempt_ns=[attempt["start"], attempt["finish"]],
                reversed_event=adjust["original_event"], reversal=adjust["reversal_event"],
                reversal_deliveries=visits, reversed_net_units=adjust["original_net_units"],
                replacement_event=adjust["replacement_event"],
                replacement_committed_at_ns=adjust["replacement_committed_at_ns"])


def online_delivery(order, resources):
    """Only fully received calls in intervals known to be outside the training leases."""
    review = resources["resource_closeout"]["compute_review"]
    basis = review["basis"]
    old, new = basis["leases"]
    local = resources["training_relay"]["local"]
    placement = resources["placement"]
    progress = local["first_progress"]
    require(old["close_bounds_ns"] == local["close_bounds_ns"] and basis["stop_durable_ns"] == local["stop_durable_ns"]
            and basis["replacement_committed_at_ns"] == local["first_commit_ns"]
            and basis["meter_sha256"] == resources["receipt_restart"]["order"]["local_delivery_sha256"]
            and basis["return_sha256"] == resources["resource_closeout"]["device_review"]["return_sha256"]
            and {str(s["epoch"]): s["net_units"] for s in (old, new)} == progress["net_by_epoch"]
            and basis["replacement_event"] == progress["credited_event"]
            and placement["training_return"]["free_delta"]["online"] == 0
            and all(s["service_alive"] is True for s in order["states"]), "unbound online reservation")

    def delivered(start, end):
        ids = complete_batches(order["api"], start, end)
        calls = [order["api"][i] for i in ids]
        return dict(start_ns=start, end_ns=end, batches=len(ids), **batch_usage(order, calls))

    return dict(actor=order["owners"][0], protected_cpu_slots=placement["protected_cpu_slots"],
                between_leases=delivered(old["close_bounds_ns"][1], new["issue_bounds_ns"][0]),
                after_return=delivered(new["close_bounds_ns"][1], order["stop_ns"]))


def _id(value):
    return type(value) is str and bool(value) and value == value.strip()


def _lease_keys(target, basis):
    """Require the audited handover, including the corrected rather than attempted work."""
    require(type(basis) is dict and basis.get("return_sha256") == fingerprint(target)
            and _id(basis.get("meter_sha256")) and type(basis.get("leases")) is list and len(basis["leases"]) == 2
            and basis.get("reversal_deliveries") and type(basis.get("reversed_net_units")) is int
            and basis["reversed_net_units"] == 0, "compute_basis")
    events, leases = [], []
    for row in basis["leases"]:
        require(type(row) is dict and _id(row.get("owner")) and type(row.get("epoch")) is int
                and type(row.get("events")) is list and row["events"] and all(map(_id, row["events"]))
                and type(row.get("net_units")) is int and row["net_units"] == len(row["events"]), "compute_lease")
        events.extend(row["events"])
        leases.append([row["owner"], row["epoch"]])
    require(leases[0][0] != leases[1][0] and 0 < leases[0][1] < leases[1][1]
            and leases[-1] == [target["owner"], target["epoch"]]
            and len(set(events)) == len(events) == target["step"] and events[-1] == target["event"]
            and basis.get("replacement_event") == basis["leases"][1]["events"][0]
            and all(_id(basis.get(k)) and basis[k] not in events for k in ("reversed_event", "reversal")),
            "compute_handover")
    return leases


def _balance(target, device, basis, statement, bill, receipt):
    """Compare a separately verified provider meter and settlement history with the invoice."""
    scope = dict(order=target["order"], run=target["run"], scope="managed_training",
                 return_sha256=fingerprint(target), basis_sha256=fingerprint(basis),
                 release_receipt_id=device["receipt_id"])
    identifiers = {"meter_id", "clock_id", "tariff_id"}
    require(type(statement) is dict and set(statement) == set(scope) | identifiers | {"allocations"}
            and all(statement[k] == v for k, v in scope.items())
            and all(_id(statement[k]) for k in identifiers), "compute_statement")
    require(type(receipt) is dict and _id(receipt.get("receipt_id"))
            and same(receipt, dict(statement, receipt_id=receipt["receipt_id"]))
            and bill.get("order") == scope["order"] and bill.get("run") == scope["run"], "compute_receipt")
    leases = _lease_keys(target, basis)
    allocations = statement["allocations"]
    require(type(allocations) is list and allocations, "missing_allocation")
    fields = {"allocation_id", "node_id", "device_id", "stop_receipt_id"}
    seen, stops, payments, covered = set(), set(), set(), []
    previous = duration = accrued = settled = 0
    for row in allocations:
        require(type(row) is dict and set(row) == fields | {
                    "leases", "start_ns", "stop_ns", "accrued", "settled", "settlement_id"}
                and all(_id(row[k]) for k in fields) and row["allocation_id"] not in seen
                and row["stop_receipt_id"] not in stops and type(row["leases"]) is list and row["leases"]
                and type(row["start_ns"]) is type(row["stop_ns"]) is int
                and previous <= row["start_ns"] < row["stop_ns"], "compute_stop")
        require(type(row["accrued"]) is type(row["settled"]) is int
                and 0 <= row["settled"] <= row["accrued"], "compute_amount")
        if row["settled"]:
            require(_id(row["settlement_id"]) and row["settlement_id"] not in payments, "compute_settlement")
            payments.add(row["settlement_id"])
        else:
            require(row["settlement_id"] is None, "unexpected_settlement")
        seen.add(row["allocation_id"])
        stops.add(row["stop_receipt_id"])
        covered.extend(row["leases"])
        previous = row["stop_ns"]
        duration += previous - row["start_ns"]
        accrued += row["accrued"]
        settled += row["settled"]
    require(same(covered, leases) and all(allocations[-1][k] == device[k]
            for k in ("allocation_id", "node_id", "device_id")), "compute_allocation")
    due = accrued - settled
    require(type(bill.get("compute")) is int and bill["compute"] == due, "compute_total")
    return dict(receipt_id=receipt["receipt_id"], statement_sha256=fingerprint(statement), clock_id=statement["clock_id"],
                tariff_id=statement["tariff_id"], meter_id=statement["meter_id"],
                stop_receipts=[a["stop_receipt_id"] for a in allocations],
                provider_duration_ns=duration, accrued=accrued, settled=settled, compute_due=due,
                decision="matched" if due == 0 else "hold")


def review(device_review, device, basis, statement, bill):
    missing, conflicts = [], []
    receipt = bill.get("compute_receipt") if type(bill) is dict else None
    for key, absent in (("bound_device_release", device_review["decision"] != "matched"),
                        ("training_lease_basis", basis is None), ("provider_stop_statement", statement is None),
                        ("compute_invoice_receipt", receipt is None)):
        if absent:
            missing.append(key)
    result = dict(basis=basis, basis_sha256=fingerprint(basis) if basis is not None else None,
                  missing=missing, conflicts=conflicts, provider_duration_ns=None, compute_due=None, decision="hold")
    if not missing:
        try:
            result.update(_balance(device_review["target"], device, basis, statement, bill, receipt))
        except ValueError as error:
            conflicts.append(str(error))
    return result
