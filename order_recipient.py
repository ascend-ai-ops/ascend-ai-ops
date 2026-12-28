"""Bind a held tool intent to its own inquiry. Replay only the independent recipient ledger."""
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from alarm_review import require, same
from cut_review import fingerprint
from recipient_agent import review_votes
from recipient_book import Book
from recipient_evidence import COPY, compare
from recipient_watch import FIELDS, archive
from tool_receipts import reconcile


def pending_inquiry(order, resources):
    source, tools = resources["source"], resources["tool_review"]
    run = source["run"]
    scope = [tools["tenant"], tools["project"]]
    business = order["order"]
    policy = business["events"][-1]["snapshot"]
    confirmed, pending = reconcile(business, policy)
    require(run == tools["run"] == business["run"] == resources["meter_file_identity"]["order"]["run"]
            and run.split("-")[0] != COPY[0] and order["dispatch"]["scope"] == [*scope, run]
            and tools["read_only"] is resources["read_only"] is True and tools["all_confirmed"] is False
            and same(confirmed, tools["confirmed"]) and same(pending, resources["pending_tool_intents"])
            and (policy[0], policy[3]) == (tools["current_version"], tools["current_epoch"]),
            "unbound tool inquiry")
    held, = pending
    key = [*scope, held["request"]]
    intent, = [row for row in business["intents"] if row[:3] == key]
    require(held["request"] == "repair" and held["receipt"] is None and held["resend_allowed"] is False
            and held["reason"] == "superseded_epoch" and held["epoch"] < tools["current_epoch"]
            and tools["repair"]["rollback"] == "hold" and not any(row[1:4] == key for row in business["tickets"]),
            "unexpected recipient disposition")
    # The exported intent lacks the asset. Neither another project's ticket nor the scenario
    # generator can supply a customer payload or certify that the recipient did not act.
    lookup = dict(run=run, key=key, version=held["version"], issued_epoch=held["epoch"],
                  source_order_sha256=source["sha256"]["order"], intent_sha256=fingerprint(intent),
                  missing=["original_request_asset", "registered_recipient_instance",
                           "original_batch_seal", "sealed_inventory", "matching_recipient_probe"])
    current = dict(run=run, request=held["request"], status=held["status"], reason=held["reason"],
                   current_epoch=tools["current_epoch"], excluded_receipts=held["excluded_other_projects"],
                   confirmed_requests=len(confirmed), proved_absent=None, resend_allowed=held["resend_allowed"],
                   cancel_allowed=False, decision=tools["repair"]["rollback"], action=held["action"])
    return current, lookup


def duty_handoff(order, current, lookup):
    """An incident review does not decide the disposition of a work order."""
    incident, = order["order"]["incidents"]
    tenant, project, event, actor, reviewer = incident
    stop = order["inflight"]
    require(lookup["key"] == [tenant, project, current["request"]] and event == "alert"
            and actor != reviewer and stop["record"] == [[tenant, project, current["run"], "reviewed"]]
            and current["proved_absent"] is None and current["resend_allowed"] is current["cancel_allowed"] is False,
            "unrelated duty review")
    return dict(run=current["run"], key=lookup["key"], lookup_sha256=fingerprint(lookup),
                reviewed_incident=dict(event=event, actor=actor, reviewer=reviewer),
                work_order_decision=None, action="obtain_original_recipient_evidence",
                blocked=["retry", "cancel", "post"], decision=current["decision"])


def check_probes(book, flow, stage, orders=None):
    frame = flow[stage]
    batch = flow["orders"] if orders is None else orders
    require(len(batch) == len(frame["probes"]), "wrong probe count")
    results = [book.observe(order[3], order[2], reply) for order, reply in zip(batch, frame["probes"])]
    require(same(results, frame["results"]) and same(book.snapshot(), frame["state"]),
            "recipient lookup differs from archive: " + stage)
    return results


def duty_dispute(data, state, conflict):
    """Carry the specific disputed posting across a failed scrape. Panel values are counts."""
    disputed = [(key, epoch, ticket) for key, epoch, phase, ticket in state["phases"] if phase == "dispute"]
    (key, epoch, ticket), = disputed
    probe = conflict["probe"]
    project = probe["order"][1]
    require(probe["order"][2:4] == [key, epoch] and probe["ticket"] != ticket
            and [key, epoch, probe["store"], ticket] in state["units"], "dispute lost original posting")
    down, restored = data["handoff-trace"][-2:]
    metrics = data["delivery-metrics"]["conflict"]
    require(down["name"] == "down" and down["up"] == [0] and not any(down["panels"].values())
            and restored["name"] == "restored" and restored["up"] == [1]
            and ["WorkOrderDispute", project] in restored["alerts"]
            and metrics["w_disputes"] == len(disputed) and metrics["w_posted"] == len(state["units"])
            and all(restored["panels"][str(i)] == {project: metrics["w_"+field]}
                    for i, field in enumerate(FIELDS, 1)), "restored panels disagree with dispute ledger")
    return dict(request=key, epoch=epoch, store=probe["store"], retained_ticket=ticket,
                conflicting_ticket=probe["ticket"], outage_alerts=down["alerts"],
                restored_alerts=restored["alerts"], restored_panels=len(restored["panels"]),
                action="manual_review", retained_units=len(state["units"]))


def replay_decisions(book, data, absent, posted):
    flow = data["recipient-flow"]
    votes = review_votes(book, flow["orders"], flow["first"]["seal"])
    reviewed = book.snapshot()
    require(same(dict(votes=[v["result"] for v in votes], state=reviewed), flow["review"])
            and [key for key, _, _ in reviewed["reviews"]] == absent and reviewed["units"] == posted,
            "review outside confirmed absences")
    approved, = [key for key, _, verdict in reviewed["reviews"] if verdict == "retry"]
    original, = [p for p in flow["known"]["probes"] if p["order"][2] == approved]
    retry = list(original["order"])
    retry[3] = 2
    registered, observed = flow["owners"][1]
    book.begin(flow["successor"], [retry], registered)
    require(book.claim(2, approved) == [flow["successor"], retry] and book.claim(2, approved) is None
            and flow["retry"] == [{"status": "no_reply"}] and book.snapshot()["units"] == posted,
            "duplicate or premature retry posting")
    require(book.seal(2, flow["second"], observed), "unconfirmed retry seal")
    check_probes(book, flow, "recovered", [retry])
    recovered = book.snapshot()["units"]
    new, = [unit for unit in recovered if unit not in posted]
    duplicate, = check_probes(book, flow, "duplicate", [retry])
    late = book.observe(1, approved, original)
    require(same(dict(outcome=late, state=book.snapshot()), flow["late"])
            and book.snapshot()["units"] == recovered, "late reply changed accounting")

    conflict = flow["conflict"]
    key = conflict["probe"]["order"][2]
    prior, = [p for p in flow["known"]["probes"] if p["order"][2] == key]
    attempts = [book.observe(1, key, conflict["probe"]), book.observe(1, key, prior), book.claim(1, key)]
    state = book.snapshot()
    require(same(attempts, conflict["attempts"]) and same(state, conflict["state"])
            and state["units"] == recovered, "dispute changed postings or allowed another claim")
    return dict(votes=votes, retry_posting=new, repeat=duplicate, late_original=late,
                new_after_recovery=len(state["units"])-len(recovered), dispute_attempts=attempts,
                duty_handoff=duty_dispute(data, state, conflict))


def replay():
    # archive verifies the pinned source, independent business audit and dashboard snapshots.
    data, _ = archive(COPY)
    flow = data["recipient-flow"]
    summary = compare(flow)
    registered, observed = flow["owners"][0]
    old, fresh = flow["old_copy"], flow["fresh_copy"]
    first = flow["first"]
    with TemporaryDirectory() as root, closing(Book(Path(root)/"control.db", flow["run"], True)) as book:
        # Reconstruct the interrupted claims in a private controller only. No ticket client.
        book.begin(flow["primary"], flow["orders"], registered)
        for order in flow["orders"]:
            require(book.claim(1, order[2]) == [flow["primary"], order], "unmatched claim")
        opened = check_probes(book, flow, "open")
        require(not book.seal(1, old["manifest"], old["origin"])
                and same(book.snapshot(), old["result"]["state"]), "old copy originated the seal")
        require(book.seal(1, first, observed), "original seal rejected")
        blind = check_probes(book, flow, "blind")
        require(book.seal(1, fresh["manifest"], fresh["origin"]), "unconfirmed post-seal copy")
        known = check_probes(book, flow, "known")
        posted = book.snapshot()["units"]
        repeated = check_probes(book, flow, "repeat")
        require(same(book.snapshot()["units"], posted), "repeated lookup changed postings")
        absent = [order[2] for order, result in zip(flow["orders"], known) if result == "absent"]
        require(len(absent) == summary["verified_absent"] and blind.count("hold") == summary["held"]
                and len(posted) == known.count("posted") and not summary["release"], "inconsistent recipient totals")
        decisions = replay_decisions(book, data, absent, posted)
    return dict(status="verified_isolated_cpu_replay", scope=first["scope"], store=first["store"],
                registered_instance=registered, original_seal=first["seal"],
                open_held=opened.count("hold"), old_copy_seal=old["manifest"]["seal"],
                false_absences=summary["false_absences"], unreachable_held=blind.count("hold"),
                corroborating_instance=fresh["origin"], posted=posted, proved_absent=absent,
                duplicate_lookups=repeated.count("duplicate"), new_on_repeat=repeated.count("posted"),
                decisions=decisions)


def review(order, resources):
    current, lookup = pending_inquiry(order, resources)
    run, revision, digest = COPY
    reference = dict(source=dict(run=run, revision=revision, archive_sha256=digest), release=False)
    try:
        reference.update(replay())
    except (FileNotFoundError, ValueError) as error:
        reference.update(status="unverified", reason="missing" if isinstance(error, FileNotFoundError) else str(error))
        action = "verify_recipient_archive"
    else:
        closeout = resources["resource_closeout"]
        action = "review_device_release" if "device" in closeout["missing_receipts"] else "await_site_receipts"
    return dict(order=current, reference=reference, next_action=action), lookup, duty_handoff(order, current, lookup)
