"""Separate a verified read-only recovery from the current order's missing confirmation."""
from alarm_review import require, same
from closed_book import original_position
from cut_evidence import KEY, PIN, REV, verified_archive
from cut_review import fingerprint
from cut_trial import delivery_message
from meter_review import ordinary_cohort
from meter_service import validate
from takeover_evidence import REWIND


def pending_receipts(order, resources):
    rewind = resources["meter_rewind"]
    prior, evidence = rewind["order"], rewind["reference"]
    source, closeout = resources["source"], resources["resource_closeout"]
    bill = resources["training_review"]
    meter = order["order"]["meter"]
    run = prior["run"]
    require(run == source["run"] == bill["run"] == order["order"]["run"]
            and order["dispatch"]["scope"] == [prior["tenant"], prior["project"], run]
            and prior["volume"] == resources["contract"]["volume"]
            and fingerprint(meter) == prior["local_delivery_sha256"]
            and prior["net_units"] == bill["net_units"] and bill["status"] == "matched"
            and closeout["status"] == "pending" and "billing" in closeout["missing_receipts"]
            and prior["missing_receipts"] == closeout["missing_receipts"]
            and prior["decision"] == "hold" and prior["independent_confirmation"] is None
            and all(prior[k] is False for k in ("promote_allowed", "resend_allowed", "reserve_standby"))
            and resources["read_only"] is True and evidence["release"] is False
            and evidence["status"] == "verified_isolated_cpu_replay" and REWIND[0] in evidence["sources"]
            and evidence["sender_floor_retained"] is True, "unbound closed-order review")

    # Identify what would need a recipient receipt after an apparently balanced snapshot.
    early, = [p for p in prior["prefixes"] if p["same_net"] and p["stale_charges"]]
    start = early["deliveries"]
    messages = [delivery_message(order, row) for row in meter]
    for message in messages:
        validate(message)
    # One lookup per original event. A repeated credit cannot create a second work item.
    pending = {}
    seen = []
    for p in prior["prefixes"]:
        n, first = p["deliveries"], p["first_delivery"]
        if n <= start:
            continue
        require(0 < first <= n <= len(messages), "invalid receipt position")
        message = messages[n-1]
        require(first == next(i for i, m in enumerate(messages, 1) if same(m, message))
                and meter[n-1]["line"]["event"] == p["event"], "unbound receipt position")
        seen.append(n)
        target = pending.setdefault(first, dict(local_first=first, event=p["event"], deliveries=[],
                                               owner=message["owner"], epoch=message["compute"],
                                               reverses=meter[n-1]["line"]["reverses"]))
        target["deliveries"].append(n)
    require(pending and seen == list(range(start+1, len(meter)+1)), "missing local deliveries")
    current = dict(run=run, tenant=prior["tenant"], project=prior["project"],
                   snapshot_deliveries=start, local_net_units=bill["net_units"],
                   needs_recipient_confirmation=list(pending.values()),
                   independent_confirmation=prior["independent_confirmation"],
                   decision=prior["decision"], promote_allowed=prior["promote_allowed"],
                   resend_allowed=prior["resend_allowed"], reserve_standby=prior["reserve_standby"],
                   missing_receipts=prior["missing_receipts"])
    return current, messages


def compare_receipts(order, messages, budget):
    bundle, report = verified_archive()
    doc, result = bundle["cut"], bundle["result"]
    archived = bundle["packet"]["order"]
    history = doc["history"]
    before, after = result["before"], result["restored"]
    old, full = before["head"][0], after["head"][0]
    require(report["release"] is False and doc["run"] != order["order"]["run"]
            and same(before, result["after"]) and same(after, result["again"])
            and old < full == len(history) and len(result["answers"]) == full-old,
            "unrelated or changed closed copy")
    lookups = []
    for n, answer in enumerate(result["answers"], old+1):
        message = delivery_message(archived, archived["order"]["meter"][n-1])
        first = original_position(history, message)
        require(first == answer["position"] and message["event"] == answer["event"]
                and answer["additional_units"] == 0, "wrong original receipt")
        lookups.append(dict(delivery=n, original_position=first, additional_units=answer["additional_units"]))

    # Neither matching step contents nor matching delivery numbers identify a bill.
    matches = [i for i, msg in enumerate(messages, 1) if original_position(history, msg) is not None]
    require(not matches, "cross-run receipt accepted")
    checkpoints = {(step, digest) for step, _, _, digest in archived["steps"]}
    shared = [step for step, _, _, digest in order["steps"] if (step, digest) in checkpoints]
    cohort = ordinary_cohort(archived)
    return dict(status="verified_isolated_cpu_replay", run=doc["run"], hosts=report["hosts"],
                confirmation_sha256=bundle["audit"]["pin"],
                same_contract=same(order["order"]["contract"], archived["order"]["contract"]),
                matching_checkpoint_steps=shared, current_order_receipt_matches=matches,
                rolled_back_to={name: head[0] for name, head in before.items()},
                stale_replay_units=report["stale_replay_total"], stale_unchanged=True,
                rebuilt_to={name: head[0] for name, head in after.items()}, rebuilt_unchanged=True,
                read_only_lookups=lookups, effective_units=report["effective"],
                refusals=result["rejections"], alarm_late=report["alarm_late"], red_confirmation_ns=report["meter_ns"],
                ordinary_budget_ns=budget, ordinary_batches=len(cohort),
                ordinary_late=[r[0] for r in cohort if r[6]-r[2] > budget],
                ordinary_max_ns=max(r[6]-r[2] for r in cohort))


def review(order, resources):
    current, messages = pending_receipts(order, resources)
    reference = dict(source=dict(run=KEY, revision=REV, archive_sha256=PIN), release=False)
    try:
        budget = resources["meter_takeover"]["order"]["ordinary_budget_ns"]
        reference.update(compare_receipts(order, messages, budget))
    except (FileNotFoundError, ValueError) as error:
        reference.update(status="unverified", reason="missing" if isinstance(error, FileNotFoundError) else str(error))
        action = "verify_closed_order_archive"
    else:
        # An open order can have the same local prefix on either side of a recipient commit.
        if (current["snapshot_deliveries"] == reference["rolled_back_to"]["sender"]
                and current["independent_confirmation"] is None and not reference["current_order_receipt_matches"]):
            action = "review_receipt_restart"
        else:
            action = "await_site_receipts"
    return dict(order=current, reference=reference, next_action=action)
