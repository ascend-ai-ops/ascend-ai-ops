"""Join the order's outstanding bill to a read-only review of same-volume meter recovery."""
import json

from alarm_review import require, same
from cut_review import fingerprint
from meter_outbox import receipt_positions, settlement
from publication_restart import PIN as RESTART_PIN, RUN as RESTART, meter_review
from recovery_orders import read_pinned
from volume_review import audit, head

RUN = "51295846134"
REV = "b529613f6765d9be3a5955581d8d16b275158bf4"
PIN = "07b5e0c52fc174ea54b2b02c6f28a2d99eb3dc2e38b6787e4fc7aaa7362d26ff"


def order_lookup(order, resources):
    """Resolve local positions only. The training volume does not identify a meter book."""
    controller = resources["publication_restart"]
    prior, reference = controller["order"], controller["reference"]
    pending = resources["receipt_restart"]["order"]
    rewind = resources["meter_rewind"]["order"]
    closeout = resources["resource_closeout"]
    billing = closeout["billing_review"]
    queries = billing["publication_queries"]
    meter = order["order"]["meter"]
    run = prior["run"]
    require(run == pending["run"] == rewind["run"] == billing["run"] == order["order"]["run"]
            and order["dispatch"]["scope"] == [pending["tenant"], pending["project"], run]
            and len({run.split("-")[0], RESTART, RUN}) == 3
            and (reference["source"]["run"], reference["source"]["archive_sha256"]) == (RESTART, RESTART_PIN)
            and reference["status"] == "verified_isolated_cpu_replay" and reference["release"] is False
            and reference["simulated_meter"]["ack_gaps"] and resources["read_only"] is True
            and fingerprint(meter) == pending["local_delivery_sha256"] == rewind["local_delivery_sha256"]
            and closeout["status"] == "pending" and "billing" in closeout["missing_receipts"]
            and prior["decision"] == billing["decision"] == "hold"
            and prior["resend_allowed"] is pending["promote_allowed"] is False
            and prior["recipient_net"] is billing["recipient_net"] is rewind["independent_confirmation"] is None,
            "unbound meter volume review")

    replacement, credit = billing["pending_events"]
    original = queries[credit]["charge"]
    require(queries[replacement]["requires_receipt"] is None and queries[credit]["requires_receipt"] == replacement
            and [original] == resources["reversed_training_events"], "unrelated correction")
    history = {p["deliveries"]: p for p in rewind["prefixes"]}
    # Keep the original charge in the lookup, even though it is no longer in the final bill.
    entries = {}
    for name in (original, replacement, credit):
        visits = [i for i, row in enumerate(meter, 1) if row["line"]["event"] == name]
        require(visits, "missing local event")
        first = meter[visits[0]-1]
        line = first["line"]
        request = queries[replacement if name == replacement else credit]
        require([line["tenant"], line["order"], line["run"]] == order["dispatch"]["scope"]
                and (line["step"], line["owner"], first["epoch"]) ==
                (request["step"], request["owner"], request["compute_epoch"])
                and line["reverses"] == (original if name == credit else "")
                and all(same(meter[i-1], first) for i in visits), "changed local bill")
        if name != original:
            require(visits == request["deliveries"] and all(
                history[i]["first_delivery"] == visits[0] and history[i]["delta"] ==
                (line["units"] if i == visits[0] else 0) for i in visits), "changed correction history")
        entries[name] = dict(first=visits[0], retries=visits[1:], local_units=line["units"],
                             event_sha256=fingerprint(first))
    require(entries[original]["first"] < entries[replacement]["first"] < entries[credit]["first"]
            and entries[original]["local_units"] == entries[replacement]["local_units"] ==
            -entries[credit]["local_units"] == 1, "invalid charge and reversal")
    lookup = dict(tenant=pending["tenant"], project=pending["project"], run=run, local_events=entries,
                  request_first=replacement, blocked_until_confirmed=credit,
                  missing=["meter_volume_binding", "writer_epoch", "external_history_anchor",
                           "recipient_visits", "dispute_history", "sender_ack_history"])
    return dict(run=run, decision=prior["decision"], local_net_units=prior["local_net_units"],
                recipient_net=billing["recipient_net"], promote_allowed=pending["promote_allowed"],
                resend_allowed=prior["resend_allowed"]), lookup


def recovered_credit(data, gap):
    """Check the replacement's first snapshot before consulting any subsequent retries."""
    handover = data["handover"]
    node = handover["nodes"][1]
    book = node["main"]
    crash, = [row["evidence"] for row in data["exits"] if row["at"][1] == "reply-lost"]
    key = handover["exits"][0]["event"]
    before = node["anchor"][0]
    original, = receipt_positions(book["visits"])[key]
    credit, = [m for m in book["events"] if m["event"] == key]
    # The external anchor counts deliveries, including duplicates, not distinct receipts.
    earlier = book["visits"][:before]
    prefix = dict(events=book["events"][:len(receipt_positions(earlier))], visits=earlier)
    records = data["records"][:crash["catalog"]]
    anchored = settlement(RUN, records, prefix)
    recovered = settlement(RUN, records, book)
    require(head(prefix) == node["anchor"] and head(book) == node["binding"]["head"]
            and original == before + 1 == crash["visits"] == len(book["visits"])
            and len(prefix["events"]) == crash["sent"] and len(book["events"]) == crash["received"]
            and same(credit, data["outbox"][crash["out"]-1][0]) and credit["units"] == -1
            and recovered == "matched",
            "missing committed credit at meter restart")
    visits = receipt_positions(handover["final"]["visits"])
    require(key == gap["event"] and original == gap["original_visit"]
            and visits[key] == [original, gap["replay_visit"]] and gap["replay"] == "duplicate"
            and visits[credit["reverses"]][0] <= before, "unrelated redelivery")
    return dict(event=key, public_lease_id=credit["lease_id"], step=credit["step"],
                charge_visit=visits[credit["reverses"]][0], external_anchor=node["anchor"],
                recovered_head=node["binding"]["head"], first_visit=original, posted=credit["units"],
                replay_visit=gap["replay_visit"], replay_delta=0,
                anchor_only=anchored, at_recovery=recovered,
                net_before=sum(m["units"] for m in prefix["events"]),
                net_at_recovery=sum(m["units"] for m in book["events"]))


def replay(data):
    checked = audit(data, REV, RUN)
    handover = data["handover"]
    nodes = handover["nodes"]
    meter, _ = meter_review(data, RUN)
    credit = recovered_credit(data, meter["ack_gaps"]["reply-lost"])
    probe = RUN + "-probe"
    states = [settlement(probe, data["records"], node["probe"]) for node in nodes[2:]]
    main = settlement(RUN, data["records"], handover["final"])
    require(states == handover["statuses"] and states[-1] == checked["probe"]
            and same(nodes[2]["probe"]["events"], handover["dispute"]["events"])
            and same(handover["final"], handover["receiver"]) and main == "matched"
            and meter["net_units"] == checked["units"] and checked["release"] is False,
            "lost dispute or changed main bill")
    return dict(status="verified_isolated_cpu_replay", volume=handover["volume"], mount=nodes[0]["mount"][1],
                startup_visits=[n["binding"]["head"][0] for n in nodes], recovered_credit=credit,
                obsolete_epoch=nodes[2]["binding"]["epoch"],
                denied={k: row[0] for k, row in zip(("ready", "read", "write"), handover["stale"])},
                probe=dict(run=probe, after_rollback=states[0], before_commit=states[1], after_restart=states[2],
                           conflict_event=handover["dispute"]["visits"][-1][0], originals_unchanged=True),
                main=dict(status=main, deliveries=meter["deliveries"], unique_events=meter["unique_events"],
                          net_units=meter["net_units"], unchanged=True))


def review(order, resources):
    current, lookup = order_lookup(order, resources)
    reference = dict(source=dict(run=RUN, revision=REV, archive_sha256=PIN), release=False)
    try:
        raw = read_pinned(RUN, {"volume": PIN})["volume"]
        reference.update(replay(json.loads(raw)))
    except (FileNotFoundError, ValueError) as error:
        reference.update(status="unverified", reason="missing" if isinstance(error, FileNotFoundError) else str(error))
        action = "verify_meter_volume_archive"
    else:
        credit = reference["recovered_credit"]
        # A copy restored only through the trusted prefix would still lack this credit.
        if credit["anchor_only"] == "pending" and current["recipient_net"] is None:
            action = "review_meter_fork"
        else:
            action = "await_site_receipts"
    return dict(order=current, reference=reference, next_action=action), lookup
