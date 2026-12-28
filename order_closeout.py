"""Read-only comparison of provider charges and the customer's original meter receipts."""
from alarm_review import require, same
from cut_review import fingerprint
from fork_journal import head
from lease_bill import match_epochs
from tenant_drill import reconcile_return


def provider_summary(result):
    # Matching a network or retention charge establishes the amount, not its payment.
    checks = {key: result[key + "_review"] for key in ("device", "network", "volume", "compute")}
    due = dict(compute=checks["compute"]["compute_due"], network=checks["network"]["network_due"],
               storage=checks["volume"]["storage_due"])
    outstanding = [key for key, value in due.items() if value is not None and value > 0]
    zero = None
    if outstanding:
        zero = False
    elif result["status"] == "matched" and all(value == 0 for value in due.values()):
        zero = True
    return dict(status=result["status"], checks={k: v["decision"] for k, v in checks.items()},
                missing_receipts=result["missing_receipts"],
                missing={k: v["missing"] for k, v in checks.items() if v["missing"]},
                conflicts={k: v["conflicts"] for k, v in checks.items() if v["conflicts"]},
                due=due, outstanding=outstanding, zero_balance=zero)


def recipient_summary(order, scope, queries, witness, rows):
    """An independent frozen head covers original receipts, not sender retries or reply deltas."""
    pending = [q["event"] for q in queries]
    result = dict(confirmed=None, recipient_net=None, pending_events=pending, original_receipts={},
                  missing=[], conflicts=[], decision="hold")
    if witness is None:
        result["missing"].append("independent_recipient_head")
    if rows is None:
        result["missing"].append("original_receipts")
    if result["missing"]:
        return result
    # The original audit checked the full payload of every retry, including the lease epoch.
    meter = order["order"]["meter"]
    originals = {row["line"]["event"]: row for row in meter}
    try:
        require(type(rows) is list and len(rows) <= len(originals), "receipt_count")
        require(len(rows) >= queries[0]["deliveries"][0] - 1, "recipient_before_snapshot")
        require(same(witness, dict(scope, head=head(rows))), "recipient_head")
        ids = {}
        for row, (event, expected) in zip(rows, originals.items()):
            require(type(row) is dict and set(row) == {"receipt_id", "entry"}
                    and same(row["entry"], expected), "recipient_entry")
            key = row["receipt_id"]
            require(type(key) is str and key.strip() == key and key and key not in ids.values(), "receipt_id")
            ids[event] = key
    except ValueError as error:
        result["conflicts"].append(str(error))
        return result

    entries = [row["entry"] for row in rows]
    matched = match_epochs(order["steps"], order["leases"], scope["run"], entries)
    result.update(confirmed=len(rows), head=witness["head"],
                  recipient_net=sum(row["line"]["units"] for row in entries),
                  pending_events=[event for event in pending if event not in ids],
                  original_receipts={event: ids[event] for event in pending if event in ids})
    if len(rows) == len(originals) and matched == "matched" and not result["pending_events"]:
        result["decision"] = "matched"
    return result


def review(order, resources, packet=None):
    """Preserve the original decision. Supplemental records only affect this offline comparison."""
    archived = resources["resource_closeout"]
    device, bill = archived["device_review"], archived["billing_review"]
    target, basis = device["target"], archived["compute_review"]["basis"]
    restart = resources["receipt_restart"]["order"]
    queries = restart["receipt_queries"]
    scope = dict(order=target["order"], run=target["run"], return_sha256=device["return_sha256"],
                 meter_sha256=basis["meter_sha256"])
    require(resources["read_only"] is True and resources["contract"] == scope["order"]
            and scope["run"] == bill["run"] == restart["run"] == order["order"]["run"]
            and scope["return_sha256"] == basis["return_sha256"] == fingerprint(target)
            and scope["meter_sha256"] == restart["local_delivery_sha256"] == fingerprint(order["order"]["meter"])
            and bill["pending_events"] == [q["event"] for q in queries] ==
                [basis["replacement_event"], basis["reversal"]]
            and queries[1]["requires_receipt"] == queries[0]["event"]
            and queries[1]["deliveries"] == basis["reversal_deliveries"], "unbound closeout")

    result, witness, rows = archived, None, None
    if packet is not None:
        require(type(packet) is dict and set(packet) == {"independent", "receipts"}, "closeout packet")
        independent, receipts = packet["independent"], packet["receipts"]
        require(type(independent) is dict and type(receipts) is dict
                and set(independent) <= {"assignment", "network", "volume", "compute", "recipient"}
                and set(receipts) <= {"device", "storage", "billing", "recipient"}, "unexpected evidence")
        witness, rows = independent.get("recipient"), receipts.get("recipient")
        records = {k: v for group in (independent, receipts) for k, v in group.items() if k != "recipient"}
        result = reconcile_return(target, basis, **records)
    provider = provider_summary(result)
    recipient = recipient_summary(order, scope, queries, witness, rows)
    recipient["next_query"] = None if recipient["conflicts"] else next(
        (q for q in queries if q["event"] in recipient["pending_events"]), None)
    blockers = []
    if provider["status"] != "matched" or provider["zero_balance"] is None:
        blockers.append("provider_reconciliation")
    if provider["outstanding"]:
        blockers.append("outstanding_charges")
    if recipient["decision"] != "matched":
        blockers.append("recipient_history")
    if bill["replacement_returned"] is None:
        blockers.append("sender_ack_history")
    if bill["decision"] != "matched" or bill["external_billable_units"] is None:
        blockers.append("external_invoice")
    if not resources["tool_review"]["all_confirmed"]:
        blockers.append("unresolved_work_order")

    if provider["conflicts"]:
        action = "resolve_provider_dispute"
    elif recipient["conflicts"]:
        action = "resolve_recipient_dispute"
    elif provider["outstanding"]:
        action = "review_outstanding_charges"
    elif "sender_ack_history" in blockers:
        action = "review_sender_ack_history"
    else:
        action = "await_site_receipts" if blockers else "review_business_closeout"
    return dict(scope=scope, evidence_sha256=fingerprint(packet) if packet is not None else None,
                provider=provider, recipient=recipient, blockers=blockers, next_action=action,
                decision="hold" if blockers else "review", resend_allowed=False, release=False)
