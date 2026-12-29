"""Compare customer acceptance to statement lines without pricing or posting them."""
from alarm_review import require, same
from cut_review import fingerprint
from volume_charges import identifier


def check_line(scope, unit, source, items, acceptance, line, missing):
    """Every original item needs an explicit customer decision, including refusals."""
    result = dict(decision="hold", unit=unit, source=source, accepted_units=None,
                  missing=missing, conflicts=[])
    if acceptance is None:
        missing.append("customer_acceptance")
    if line is None:
        missing.append("customer_statement_line")
    if missing:
        return result
    try:
        require(type(acceptance) is dict and identifier(acceptance.get("terms_id"))
                and identifier(acceptance.get("acceptance_id")), "customer_terms")
        common = dict(scope, unit=unit, terms_id=acceptance["terms_id"],
                      acceptance_id=acceptance["acceptance_id"])
        rows = acceptance.get("items")
        require(same(acceptance, dict(common, source=source, items=rows)), "acceptance_scope")
        require(type(rows) is list and len(rows) == len(items), "acceptance_count")
        for row, expected in zip(rows, items):
            require(type(row) is dict and type(row.get("accepted")) is bool
                    and same(row, dict(expected, accepted=row["accepted"])), "acceptance_item")
        units = sum(row["accepted"] for row in rows)
        digest = fingerprint(acceptance)
        require(type(line) is dict and identifier(line.get("line_id"))
                and same(line, dict(common, line_id=line["line_id"], acceptance_sha256=digest,
                                    units=units)), "customer_statement_line")
    except ValueError as error:
        result["conflicts"].append(str(error))
        return result
    result.update(decision="matched", accepted_units=units, acceptance_sha256=digest,
                  terms_id=common["terms_id"], acceptance_id=common["acceptance_id"], line_id=line["line_id"])
    return result


def review(order, resources, scope, recipient, sender, originals, acceptances, lines):
    """Keep training corrections separate from the client's original online batches."""
    require(all(type(group) is dict and set(group) <= {"training", "online"}
                for group in (acceptances, lines)), "unexpected invoice evidence")
    settlement = resources["endpoint_settlement"]["order"]
    training = resources["training_review"]
    ledger, usage = order["inference"], resources["workload"]["inference"]
    identity = [scope["order"]["tenant"], scope["order"]["number"], scope["run"]]
    require(ledger["scope"] == identity
            and all([item["tenant"], item["project"], item["run"]] == identity for item in (settlement, training))
            and settlement["external_invoice"] == "hold" and settlement["external_billable_units"] is None
            and settlement["local_commands"] == usage["commands"] and usage["scope"] == "local-ray-client"
            and usage["batches"] == len(ledger["bills"]) and ledger["retry"] == "duplicate"
            and training["status"] == "matched" and training["net_units"] == settlement["training_steps"],
            "unbound invoice basis")

    missing = []
    if recipient["decision"] != "matched":
        missing.append("matched_recipient_history")
    if sender["decision"] != "matched":
        missing.append("matched_sender_history")
    source, checkpoints = None, []
    if not missing:
        ids = {row["entry"]["line"]["event"]: row["receipt_id"] for row in originals}
        adjustment = training["adjustment"]
        source = dict(recipient_head=recipient["head"], sender_head=sender["head"],
                      reversed_receipt=ids[adjustment["original_event"]],
                      replacement_receipt=ids[adjustment["replacement_event"]],
                      reversal_receipt=ids[adjustment["reversal_event"]],
                      replacement_returned=sender["replacement_returned"],
                      reversal_delta=sender["reversal_delta"], duplicate_delta=sender["duplicate_delta"])
        checkpoints = [dict(event=c["event"], receipt_id=ids[c["event"]], checkpoint_sha256=c["checkpoint_sha256"])
                       for c in training["charges"]]
    train = check_line(scope, "accepted_checkpoint", source, checkpoints,
                       acceptances.get("training"), lines.get("training"), missing)

    # Only the verified local delivery identities are comparable. No gateway trial is a customer receipt.
    delivery = dict(scope=usage["scope"], model=usage["model"])
    batches = [dict(batch=seq, delivery_sha256=digest) for seq, digest, _, _ in ledger["bills"]]
    online = check_line(scope, "accepted_batch", delivery, batches,
                        acceptances.get("online"), lines.get("online"), [])
    if train["decision"] == online["decision"] == "matched":
        if train["line_id"] == online["line_id"] or train["acceptance_id"] == online["acceptance_id"]:
            for item in (train, online):
                item.update(decision="hold", accepted_units=None, conflicts=["reused_customer_record"])
    matched = train["decision"] == online["decision"] == "matched"
    return dict(decision="matched" if matched else "hold", review_mode="offline_synthetic_order",
                training=train, online=online, external_invoice=settlement["external_invoice"],
                external_billable_units=settlement["external_billable_units"], receivable_amount=None,
                invoice_allowed=False, collection_allowed=False)
