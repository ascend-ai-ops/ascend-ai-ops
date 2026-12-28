"""Review old training receipts and a separately witnessed journal rollback offline."""
from alarm_review import require, same
from fork_review import anchor
from order_meter_takeover import RUNS
from rewind_review import ORIGINAL
from takeover_evidence import REWIND, verified_rewind


def delivery_prefixes(meter, bill):
    """Project the verified delivery history, including retries, onto the final charges."""
    charges = {c["event"] for c in bill["charges"]}
    leases = {c["event"]: (c["step"], c["owner"], c["epoch"]) for c in bill["charges"]}
    adjustment = bill["adjustment"]
    for event in (adjustment["original_event"], adjustment["reversal_event"]):
        leases[event] = (adjustment["step"], adjustment["owner"], adjustment["epoch"])
    history = {h["received_lines"]: h for h in bill["history"]}
    first, active, prefixes = {}, set(), []
    net = 0
    for position, row in enumerate(meter, 1):
        line = row["line"]
        event = line["event"]
        original = first.setdefault(event, position)
        require((line["tenant"], line["order"], line["run"]) == (bill["tenant"], bill["project"], bill["run"])
                and leases.get(event) == (line["step"], line["owner"], row["epoch"])
                and same(row, meter[original-1]), "conflicting training receipt")
        delta = line["units"] if position == original else 0
        net += delta
        if delta == 1:
            active.add(event)
        elif delta == -1:
            require(line["reverses"] in active, "missing charge for reversal")
            active.remove(line["reverses"])
        if position not in history:
            continue
        recorded = history[position]
        require((event, delta, net) == (recorded["last_event"], recorded["last_event_units"], recorded["net_units"])
                and (active == charges) == (recorded["status"] == "matched"),
                "training attribution disagrees with receipt")
        prefixes.append(dict(deliveries=position, event=event, first_delivery=original, delta=delta,
                             net_units=net, same_net=net == bill["net_units"],
                             stale_charges=sorted(active-charges), missing_charges=sorted(charges-active),
                             status=recorded["status"], missing_deliveries=len(meter)-position))
    require(len(prefixes) == len(history) and len(first) == bill["distinct_events"]
            and net == bill["net_units"] and active == charges and len(meter) in history,
            "incomplete training history")
    return prefixes


def recovery_scope(order, resources):
    takeover = resources["meter_takeover"]
    prior, trial = takeover["order"], takeover["reference"]
    bill, closeout = resources["training_review"], resources["resource_closeout"]
    run = bill["run"]
    require(run == order["order"]["run"] == prior["run"] == resources["source"]["run"]
            and order["dispatch"]["scope"] == [bill["tenant"], bill["project"], run]
            and prior["volume"] == resources["contract"]["volume"] and resources["read_only"] is True
            and prior["decision"] == "hold" and prior["reserve_standby"] is prior["change_authorized"] is False
            and prior["reviewable_limits_ms"] == [] and trial["status"] == "verified_isolated_cpu_replay"
            and trial["release"] is False and set(trial["sources"]) == set(RUNS)
            and trial["per_order"]["read_only_remount"] is True
            and len({run.split("-")[0], ORIGINAL[0], REWIND[0], *RUNS}) == len(RUNS)+3
            and bill["status"] == "matched" and closeout["status"] == "pending"
            and prior["missing_receipts"] == closeout["missing_receipts"]
            and {"billing", "storage"} <= set(closeout["missing_receipts"]), "unbound rewind review")
    meter = order["order"]["meter"]
    prefixes = delivery_prefixes(meter, bill)
    return dict(run=run, tenant=bill["tenant"], project=bill["project"], volume=prior["volume"],
                local_delivery_sha256=anchor(meter)[1], prefixes=prefixes, net_units=bill["net_units"],
                decision=prior["decision"], reserve_standby=prior["reserve_standby"],
                promote_allowed=False, resend_allowed=False, missing_receipts=prior["missing_receipts"],
                independent_confirmation=None)


def rollback_case(case):
    state = case["before"]
    witness, = state["witness"]
    sender, = state["sender"]
    local = state["history"]
    require(same(state, case["after"]) and sender[3] > local[0], "rollback changed the evidence")
    return dict(journal=local[0], progress=witness[3], sender_floor=sender[3],
                detected_by="progress" if local != witness[3:] else "sender",
                refusal=case["reasons"][0], binding_refusal=case["reasons"][-1],
                refused=len(case["reasons"]), unchanged=True)


def replay(bill):
    record, audit = verified_rewind()
    restored = record["restore"]
    history = restored["history"]
    rollback = record["rollback"]
    cases = [rollback_case(c) for c in rollback["cases"]]
    early = cases[0]["journal"]
    confirmed = record["record"]["state"]["history"][0]
    lost = history[early:confirmed]
    retry = rollback["baseline"][2]
    require(audit["release"] is False and lost and same(retry, history[-1][2]) and same(retry, lost[0][2])
            and bill["run"] != ORIGINAL[0] and all(row[2]["run"] == ORIGINAL[0] for row in history),
            "unbound journal redelivery")
    # Even identical model states from the same tenant and step do not transfer a receipt.
    foreign = [msg["step"] for _, _, msg, _ in lost for charge in bill["charges"]
               if (msg["tenant"], msg["order"], msg["step"], msg["digest"]) ==
               (bill["tenant"], bill["project"], charge["step"], charge["checkpoint_sha256"])]
    units = [msg["units"] if result == "inserted" else 0 for _, _, msg, result in history]
    require(sum(units) == audit["net"] and sum(units[:confirmed]) == audit["net"]
            and sum(c["refused"] for c in cases)+1 == audit["rejected"], "recovery bill mismatch")
    return dict(status="verified_isolated_cpu_replay", confirmed_deliveries=confirmed,
                rollback_cases=cases, omitted_steps=[r[2]["step"] for r in lost],
                foreign_checkpoint_matches=foreign, early_net_units=sum(units[:early]),
                retried_delivery=early+1, retried_event=retry["event"],
                legacy_result=audit["original_redelivery"], legacy_delta=retry["units"],
                stale_writer=restored["stale"], restored_epoch=history[-1][0],
                restored_result=audit["restored_redelivery"], restored_delta=units[-1],
                deliveries=audit["deliveries"], unique_events=audit["unique"], net_units=audit["net"],
                sender_floor_retained=all(c["sender_floor"] == confirmed for c in cases))


def review(order, resources):
    current = recovery_scope(order, resources)
    sources = {run: dict(revision=rev, sha256=digest) for run, rev, digest in (ORIGINAL, REWIND)}
    reference = dict(sources=sources, release=False)
    try:
        reference.update(replay(resources["training_review"]))
    except (FileNotFoundError, ValueError) as error:
        reference.update(status="unverified", reason="missing" if isinstance(error, FileNotFoundError) else str(error))
        action = "verify_meter_rewind_archive"
    else:
        ambiguous = any(p["same_net"] and p["missing_deliveries"] for p in current["prefixes"])
        if ambiguous and reference["sender_floor_retained"] and current["independent_confirmation"] is None:
            action = "review_closed_order"
        else:
            action = "await_site_receipts"
    return dict(order=current, reference=reference, next_action=action)
