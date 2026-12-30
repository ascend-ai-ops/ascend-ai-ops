"""Read-only comparison of provider charges, original receipts, invoice and work-order evidence."""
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


def sender_summary(scope, queries, recipient, rows, witness, history):
    """Bind both sides of the rollback to the same independently checked original receipts."""
    result = dict(decision="hold", interruption=None, replacement_returned=None, reply_only_net=None,
                  confirmation_gap=None, missing=[], conflicts=[])
    if recipient["decision"] != "matched":
        result["missing"].append("matched_recipient_history")
    if witness is None:
        result["missing"].append("independent_sender_head")
    if history is None:
        result["missing"].append("sender_replies")
    if result["missing"]:
        return result

    from order_remote_post import ack_totals

    charge, reversal = queries
    position, = charge["deliveries"]
    credit_at, repeat_at = reversal["deliveries"]
    restored = position - 1
    require(credit_at == position + 1 == len(rows) and repeat_at == credit_at + 1, "unexpected correction plan")
    attempts = [("before", charge, position), ("after", charge, position),
                ("after", reversal, credit_at), ("after", reversal, repeat_at)]
    try:
        require(type(history) is list and len(history) == len(attempts), "incomplete_sender_history")
        replies = []
        for row, (phase, query, delivery) in zip(history, attempts):
            expected = dict(run=scope["run"], phase=phase, event=query["event"], delivery=delivery)
            require(type(row) is dict and "reply" in row and same(row, dict(expected, reply=row["reply"])),
                    "sender_attempt")
            reply = row["reply"]
            # An explicit, witnessed absence is different from an omitted record.
            if phase != "before" or reply is not None:
                require(type(reply) is dict and set(reply) == {"receipt_id", "result", "position", "delta"}
                        and reply["receipt_id"] == recipient["original_receipts"][query["event"]], "sender_receipt")
            replies.append(reply)
        first, retry, credit, repeat = replies
        before = position if first is not None else restored
        # The independently frozen recipient prefix, not the absence of a reply, proves commitment.
        require(type(witness) is dict, "sender_witness")
        prefix = witness.get("recipient_at_freeze")
        require(type(prefix) is list and len(prefix) == 2 and type(prefix[0]) is int
                and prefix[0] in (restored, position), "sender_freeze")
        frozen = prefix[0]
        require(same(witness, dict(scope, head=head(history), recipient_head=recipient["head"],
                                   recipient_at_freeze=head(rows[:frozen]), sender_before=head(rows[:before]),
                                   sender_restored=head(rows[:restored]))), "sender_witness")
        totals = ack_totals(first, retry, credit, repeat, restored=restored, before=before, frozen=frozen,
                            opening=sum(r["entry"]["line"]["units"] for r in rows[:restored]),
                            posted=rows[position-1]["entry"]["line"]["units"],
                            reversed_units=rows[credit_at-1]["entry"]["line"]["units"])
        require(totals["recipient_net"] == recipient["recipient_net"], "recipient_total")
    except ValueError as error:
        result["conflicts"].append(str(error))
        return result

    gap = totals["recipient_net"] - totals["reply_only_net"]
    if frozen == restored:
        interruption = "before_commit"
    else:
        interruption = "reply_lost" if first is None else "confirmed_before_rollback"
    result.update(**totals, head=witness["head"], interruption=interruption,
                  sender_before=before, sender_restored=restored, recipient_at_freeze=frozen,
                  first_reply_delta=first["delta"] if first is not None else None,
                  retry_delta=retry["delta"], reversal_delta=credit["delta"], duplicate_delta=repeat["delta"],
                  confirmation_gap=gap, decision="hold" if gap else "matched")
    return result


def review(order, resources, packet=None):
    """Preserve the original decision. Supplemental records only affect this offline comparison."""
    from external_invoice_basis import review as review_external_invoice_basis
    from work_order_evidence import review as review_work_order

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

    result, independent, receipts = archived, {}, {}
    if packet is not None:
        require(type(packet) is dict and set(packet) == {"independent", "receipts"}, "closeout packet")
        independent, receipts = packet["independent"], packet["receipts"]
        customer = {"recipient", "sender", "invoice", "work_order"}
        require(type(independent) is dict and type(receipts) is dict
                and set(independent) <= {"assignment", "network", "volume", "compute"} | customer
                and set(receipts) <= {"device", "storage", "billing"} | customer, "unexpected evidence")
        records = {k: v for group in (independent, receipts) for k, v in group.items()
                   if k not in customer}
        result = reconcile_return(target, basis, **records)
    provider = provider_summary(result)
    rows = receipts.get("recipient")
    recipient = recipient_summary(order, scope, queries, independent.get("recipient"), rows)
    recipient["next_query"] = None if recipient["conflicts"] else next(
        (q for q in queries if q["event"] in recipient["pending_events"]), None)
    sender = sender_summary(scope, queries, recipient, rows, independent.get("sender"), receipts.get("sender"))
    invoice = review_external_invoice_basis(order, resources, scope, recipient, sender, rows,
                                            independent.get("invoice", {}), receipts.get("invoice", {}))
    work_order = review_work_order(order, resources, independent.get("work_order", {}),
                                   receipts.get("work_order", {}))
    blockers = []
    if provider["status"] != "matched" or provider["zero_balance"] is None:
        blockers.append("provider_reconciliation")
    if provider["outstanding"]:
        blockers.append("outstanding_charges")
    if recipient["decision"] != "matched":
        blockers.append("recipient_history")
    if sender["confirmation_gap"]:
        blockers.append("sender_ack_gap")
    elif sender["decision"] != "matched":
        blockers.append("sender_ack_history")
    if invoice["decision"] != "matched" or bill["decision"] != "matched" or bill["external_billable_units"] is None:
        blockers.append("external_invoice")
    # A matching probe is evidence for a human, never a decision on the old request.
    if not resources["tool_review"]["all_confirmed"]:
        blockers.append("unresolved_work_order")

    if provider["conflicts"]:
        action = "resolve_provider_dispute"
    elif recipient["conflicts"]:
        action = "resolve_recipient_dispute"
    elif sender["conflicts"]:
        action = "resolve_sender_dispute"
    elif sender["confirmation_gap"]:
        action = "resolve_sender_ack_gap"
    elif invoice["training"]["conflicts"] or invoice["online"]["conflicts"]:
        action = "resolve_invoice_dispute"
    elif work_order["conflicts"]:
        action = work_order["next_action"]
    elif provider["outstanding"]:
        action = "review_outstanding_charges"
    elif work_order["status"] in ("present", "absent"):
        action = work_order["next_action"]
    else:
        action = "await_site_receipts" if blockers else "review_business_closeout"
    return dict(scope=scope, evidence_sha256=fingerprint(packet) if packet is not None else None,
                provider=provider, recipient=recipient, sender=sender, external_invoice_basis=invoice,
                work_order=work_order, blockers=blockers, next_action=action,
                decision="hold" if blockers else "review", resend_allowed=False, release=False)
