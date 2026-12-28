"""Read-only reconciliation of a missing training charge and its dependent reversal."""
from alarm_review import require, same
from cut_evidence import KEY as SEED, PIN as SEED_PIN
from cut_review import fingerprint
from cut_trial import delivery_message
from fork_journal import classify, head
from receipt_evidence import KEY, PIN, REV, verified_archive


def recipient_check(plan, local, held=None, committed=None):
    """Use only the frozen prefix to distinguish a missing charge from a lost reply."""
    replacement, credit = plan[local:]
    require(replacement["units"] == 1 and credit["units"] == -1
            and replacement["step"] == credit["step"]
            and any(m["event"] == credit["reverses"] for m in plan[:local]),
            "unrelated charge and reversal")
    if held is None and committed is None:
        return dict(confirmed=None, replacement="request_independent_progress",
                    replacement_delta=None, reversal="blocked")
    require(held is not None and committed is not None and held["phase"] == "held"
            and held["plan"] == fingerprint(plan) and same(held["head"], head(committed))
            and local <= len(committed) <= len(plan)
            and all(status == "inserted" and same(msg, plan[i])
                    for i, (_, _, msg, status) in enumerate(committed)), "unbound recipient progress")
    missing = classify(committed, replacement) == "inserted"
    credited = classify(committed, credit) == "duplicate"
    return dict(confirmed=len(committed),
                replacement="review_missing_charge" if missing else "lookup_original_receipt",
                replacement_delta=replacement["units"] if missing else 0,
                reversal="lookup_original_receipt" if credited else "reconcile_replacement_first")


def open_order(order, resources):
    closed = resources["closed_order"]
    prior, seed = closed["order"], closed["reference"]
    rewind, bill = resources["meter_rewind"]["order"], resources["training_review"]
    closeout = resources["resource_closeout"]
    run, meter = order["order"]["run"], order["order"]["meter"]
    local = prior["snapshot_deliveries"]
    require(run == prior["run"] == resources["source"]["run"] == bill["run"] == rewind["run"]
            and order["dispatch"]["scope"] == [prior["tenant"], prior["project"], run]
            and rewind["local_delivery_sha256"] == fingerprint(meter)
            and prior["local_net_units"] == bill["net_units"] and bill["status"] == "matched"
            and prior["missing_receipts"] == closeout["missing_receipts"]
            and closeout["status"] == "pending" and "billing" in closeout["missing_receipts"]
            and resources["read_only"] is True and prior["decision"] == "hold"
            and prior["independent_confirmation"] is None
            and all(prior[k] is False for k in ("promote_allowed", "resend_allowed", "reserve_standby"))
            and seed["status"] == "verified_isolated_cpu_replay" and seed["release"] is False
            and (seed["source"]["run"], seed["source"]["archive_sha256"]) == (SEED, SEED_PIN)
            and seed["run"] != run and seed["current_order_receipt_matches"] == []
            and seed["rolled_back_to"]["sender"] == local, "unbound restart review")

    charge, credit = prior["needs_recipient_confirmation"]
    adjustment = bill["adjustment"]
    require(0 < local <= len(meter)-2 and (charge["event"], credit["event"], credit["reverses"]) ==
            (adjustment["replacement_event"], adjustment["reversal_event"], adjustment["original_event"])
            and charge["deliveries"] == [local+1] and credit["deliveries"] == list(range(local+2, len(meter)+1))
            and [charge["local_first"], credit["local_first"]] == [local+1, local+2],
            "missing or reordered correction")
    queries = []
    for target in (charge, credit):
        row = meter[target["local_first"]-1]
        line = row["line"]
        require(all(same(meter[i-1], row) for i in target["deliveries"])
                and (line["event"], line["owner"], row["epoch"], line["step"], line["reverses"]) ==
                (target["event"], target["owner"], target["epoch"], adjustment["step"], target["reverses"]),
                "wrong receipt target")
        queries.append(dict(event=line["event"], deliveries=target["deliveries"], local_event_sha256=fingerprint(row),
                            requires_receipt=charge["event"] if line["reverses"] else None))
    # The repeated delivery is a lookup, never a second correction in the plan.
    plan = [delivery_message(order, row) for row in meter[:credit["local_first"]]]
    return dict(run=run, tenant=prior["tenant"], project=prior["project"], step=adjustment["step"],
                local_net_units=prior["local_net_units"], local_delivery_sha256=rewind["local_delivery_sha256"],
                receipt_queries=queries, recipient=recipient_check(plan, local),
                missing_for_write=["independent_recipient_progress", "old_writer_exit", "frozen_grant",
                                   "operations_approval", "billing_approval", "scoped_writer_grant"],
                decision=prior["decision"], promote_allowed=prior["promote_allowed"],
                resend_allowed=prior["resend_allowed"], reserve_standby=prior["reserve_standby"],
                missing_receipts=prior["missing_receipts"])


def boundary(row, audited, plan):
    held, grant = row["held"], row["grant"]
    prefix = row["recipient"][:held["head"][0]]
    check = recipient_check(plan, row["old"]["history"][0], held, prefix)
    receipt = row["recovered"]["receipt"]
    winner, = [r for r in row["concurrent"] if isinstance(r, dict)]
    refusal, = [r for r in row["concurrent"] if isinstance(r, str)]
    retries = [r["delta"] for r in row["again"]]
    net = sum(m["units"] for _, _, m, _ in prefix)
    require(check["confirmed"] == audited["confirmed"]
            and check["replacement_delta"] == receipt["delta"] == audited["replacement_delta"]
            and winner["delta"] == audited["reversal_delta"]
            and net + receipt["delta"] + winner["delta"] + sum(retries) == audited["total"],
            "recipient progress disagrees with bill")
    return dict(exit_code=row["exit_code"], recipient=check, confirmed_net_units=net,
                writer_epochs=[held["epoch"], grant["epoch"]],
                approval_scope_sha256=fingerprint([held, grant["writer"]]),
                replacement_position=receipt["position"], replacement_origin_epoch=receipt["origin"][0],
                former_writer_refusal=row["rejections"]["former"],
                premature_reversal=row["rejections"]["unresolved"], reversal_position=winner["position"],
                reversal_delta=winner["delta"], concurrent_refusal=refusal, retry_deltas=retries,
                net_units=audited["total"], other_refusals=audited["rejected"])


def review(order, resources):
    current = open_order(order, resources)
    closed = resources["closed_order"]
    seed_run = closed["reference"]["run"]
    reference = dict(source=dict(run=KEY, revision=REV, archive_sha256=PIN), seed_run=seed_run, release=False)
    try:
        rows, report = verified_archive()
        before, after = rows["before"], rows["after"]
        # The independent audit reconstructs this plan from the pinned training order.
        plan = [m for _, _, m, _ in before["recipient"]]
        require(report["release"] is False and all(m["run"] == seed_run for m in plan)
                and same(before["old"], after["old"]), "different snapshot or training order")
        cases = {name: boundary(rows[name], report["cases"][name], plan) for name in ("before", "after")}
        reference.update(status="verified_isolated_cpu_replay", local_head=before["old"]["history"],
                         simulated_approvals=["operations", "billing"], cases=cases)
    except (FileNotFoundError, ValueError) as error:
        reference.update(status="unverified", reason="missing" if isinstance(error, FileNotFoundError) else str(error))
        action = "verify_receipt_restart_archive"
    else:
        outcomes = {case["recipient"]["replacement_delta"] for case in cases.values()}
        if (reference["local_head"][0] == closed["order"]["snapshot_deliveries"]
                and len(outcomes) > 1 and current["recipient"]["confirmed"] is None):
            action = "review_remote_post"
        else:
            action = "await_site_receipts"
    return dict(order=current, reference=reference, next_action=action)
