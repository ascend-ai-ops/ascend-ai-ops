"""Recover the dispatch decision and reconcile durable file events without issuing work."""
import json

from alarm_review import require, same
from checkpoint_publication import RUN as PUBLICATION, PIN as PUBLICATION_PIN
from checkpoint_retention import subject
from cut_review import fingerprint
from meter_outbox import settlement
from placement_handoff import continuation
from recovery_orders import read_pinned
from restart_controller import assignment_action
from restart_review import audit

RUN = "51294078014"
REV = "cceb538b28802c868340ebf9f5fa7637e4e643f4"
PIN = "1ebf73da1a16f3ccbcd3a13afa598ccd62ad775ad20141244f89373c6cf6e5b2"


def pending_attempts(order, resources):
    """Use the order's own meter, never reconstructed identifiers from another lab."""
    target = subject(resources)
    previous = resources["checkpoint_publication"]
    job, proof = previous["order"], previous["reference"]
    closeout = resources["resource_closeout"]
    storage, billing = closeout["storage_review"], closeout["billing_review"]
    pending = resources["receipt_restart"]["order"]
    reclaim = resources["slot_reclaim"]["order"]
    require(same(storage["query"], target) and all(job[k] == target[k] for k in ("run", "volume", "step"))
            and order["order"]["run"] == billing["run"] == pending["run"] == reclaim["run"] == target["run"]
            and len({target["run"].split("-")[0], PUBLICATION, RUN}) == 3
            and proof["source"]["run"] == PUBLICATION and proof["source"]["archive_sha256"] == PUBLICATION_PIN
            and proof["status"] == "verified_isolated_cpu_replay" and proof["release"] is False
            and proof["simulated_meter"]["source"] == "in_memory" and resources["read_only"] is True
            and closeout["job"] == "finished" and closeout["status"] == "pending"
            and job["decision"] == storage["decision"] == billing["decision"] == "hold"
            and job["resume"] is reclaim["issue_lease"] is pending["resend_allowed"] is False
            and billing["recipient_net"] is None, "unbound restart scope")
    meter = order["order"]["meter"]
    queries = {}
    for query in pending["receipt_queries"]:
        rows = [meter[i-1] for i in query["deliveries"]]
        entry = rows[0]
        line = entry["line"]
        require(line["event"] == query["event"] and line["run"] == target["run"]
                and all(fingerprint(r) == query["local_event_sha256"] for r in rows),
                "changed pending delivery")
        queries[line["event"]] = dict(step=line["step"], owner=line["owner"], compute_epoch=entry["epoch"],
                                      charge=line["reverses"] or line["event"], deliveries=query["deliveries"],
                                      requires_receipt=query["requires_receipt"],
                                      missing=[k for k in ("name", "lease_id", "storage") if k not in entry])
    require(list(queries) == billing["pending_events"] == [reclaim["credited_event"], reclaim["correction_event"]]
            and queries[reclaim["credited_event"]]["charge"] in storage["charges_without_file_or_storage_epoch"]
            and queries[reclaim["correction_event"]]["charge"] == reclaim["reversed_event"],
            "different training correction")
    return dict(run=target["run"], completed_step=target["step"], decision=job["decision"],
                issue_lease=reclaim["issue_lease"], resume=job["resume"], resend_allowed=pending["resend_allowed"],
                local_net_units=pending["local_net_units"], recipient_net=billing["recipient_net"]), queries


def dispatch_review(data, units_by_lease):
    """Choose from post-exit counters first. Use the final export only to verify the choice."""
    decisions = {}
    for crash in data["exits"]:
        index, point = crash["at"]
        snap = crash["evidence"]
        if snap["catalog"] != index:
            continue  # Already registered. The existing attempt must be reconciled first.
        action = assignment_action(index, snap["assigned"], snap["dispatched"], snap["active"], snap["holds"])
        require(action != "hold", "inconsistent unregistered allocation")
        decision = dict(index=index, assigned=snap["assigned"], dispatched=snap["dispatched"],
                        active_leases=snap["active"], storage_holds=snap["holds"], action=action)
        if action != "request_grants":
            _, lease, owner, compute, storage, step, digest, state, _, _ = data["records"][index]
            trained = [t for t in data["training"] if t[0] == index]
            lookups = [t for t in data["lookups"] if t[0] == index]
            require(data["assignments"][index] == [index, lease, 1] and len(trained) == 1
                    and trained[0][1:3] == [owner, step] and trained[0][-1] == digest
                    and lookups == (trained if action == "lookup_result" else []),
                    "unconfirmed trainer result or repeated dispatch")
            decision.update(public_lease_id=lease, owner=owner, step=step, compute_epoch=compute,
                            storage_epoch=storage, training_calls=len(trained), result_lookups=len(lookups),
                            final_file_state=state, net_units=units_by_lease[lease])
        decisions[point] = decision
    return decisions


def meter_review(data, run=RUN):
    receiver = data["receiver"]
    events, visits = receiver["events"], receiver["visits"]
    sent = {m["event"]: m for m, ack in data["outbox"] if ack == 1}
    require(settlement(run, data["records"], receiver) == data["settled"] == "matched"
            and same(sent, {m["event"]: m for m in events}), "incomplete sender or receiver ledger")
    units = {}
    for msg in events:
        lease = msg["lease_id"]
        units[lease] = units.get(lease, 0) + msg["units"]
    require(units == {r[1]: int(r[7] == "live") for r in data["records"]},
            "meter does not match published attempts")
    gaps = {}
    for crash in data["exits"]:
        index, point = crash["at"]
        snap = crash["evidence"]
        if snap["received"] == snap["sent"]:
            continue
        # Credits can precede their charges. Resolve the actual received event by identity.
        pos = snap["visits"]
        msg = events[snap["received"]-1]
        key = msg["event"]
        require(snap["received"] == snap["sent"]+1
                and visits[pos-1:pos+1] == [[key, "inserted"], [key, "duplicate"]]
                and [msg["name"], msg["lease_id"]] == data["records"][index][:2]
                and msg in [m for m, _ in data["outbox"][:snap["out"]]], "unrelated acknowledgement gap")
        gaps[point] = dict(event=key, public_lease_id=msg["lease_id"], received=snap["received"], acknowledged=snap["sent"],
                           original_visit=pos, replay_visit=pos+1, replay=visits[pos][1])
    duplicates = [k for k, status in visits if status == "duplicate"]
    require(duplicates == [g["event"] for g in gaps.values()], "unexplained redelivery")
    positions = {m["event"]: i for i, m in enumerate(events)}
    early = [m["event"] for m in events if m["reverses"] and positions[m["event"]] < positions[m["reverses"]]]
    result = dict(ack_gaps=gaps, credits_before_charge=early, deliveries=len(visits), unique_events=len(events),
                  charges=sum(m["units"] == 1 for m in events), credits=sum(m["units"] == -1 for m in events),
                  net_if_counting_deliveries=sum(sent[k]["units"] for k, _ in visits),
                  net_units=sum(units.values()), status=data["settled"])
    return result, units


def replay(data):
    checked = audit(data, REV, RUN)
    meter, units = meter_review(data)
    dispatch = dispatch_review(data, units)
    # Only the prefix already indexed at this exit can select the source for the next writer.
    indexed, = [c for c in data["exits"] if c["at"][1] == "indexed"]
    size = indexed["evidence"]["catalog"]
    visible = [(r[5], r[6]) for r in data["records"][:size] if r[7] == "live"]
    plan = continuation(visible, data["records"][size-1][5])
    require(len(visible) == indexed["evidence"]["live"] and plan["prepared_committed"]
            and data["training"][size][2:4] == [plan["next_step"], plan["source_sha256"]]
            and meter["net_units"] == checked["published"] == checked["units"], "unreconciled restart")
    return dict(status="verified_isolated_cpu_replay", exits=checked["crashes"], dispatch=dispatch,
                indexed_recovery=plan, attempts=checked["attempts"], retained_bytes=checked["bytes_retained"],
                simulated_meter=meter)


def review(order, resources):
    current, queries = pending_attempts(order, resources)
    reference = dict(source=dict(run=RUN, revision=REV, archive_sha256=PIN), release=False)
    try:
        raw = read_pinned(RUN, {"restart": PIN})["restart"]
        reference.update(replay(json.loads(raw)))
    except (FileNotFoundError, ValueError) as error:
        reference.update(status="unverified", reason="missing" if isinstance(error, FileNotFoundError) else str(error))
        action = "verify_publication_restart_archive"
    else:
        action = "review_meter_volume" if reference["simulated_meter"]["ack_gaps"] else "await_site_receipts"
    return dict(order=current, reference=reference, next_action=action), queries
