"""Separate local meter consumption, receiver readback and the customer's application receipt."""
import json

from alarm_review import require, same
from checkpoint_lab import accepts
from cut_review import fingerprint
from file_identity import TARGETS, rows, verdict
from identity_review import audit
from order_meter_delivery import (PIN as DELIVERY_PIN, REV as DELIVERY_REV, RUN as DELIVERY_RUN,
                                  pending_delivery)
from order_meter_fork import REPLAY_CONTRACT
from recovery_orders import read_pinned
from rewind_review import ORIGINAL

RUN = "51332221242"
REV = "f2ed8d21b8e508ec0f344ea82d2c597f7b336e04"
PIN = "1dd0d72db412ed85edb121c717dfac10d8075d7375389e674618edb92bda3952"


def pending_application(order, resources):
    current, lookup = pending_delivery(order, resources)
    bill = resources["resource_closeout"]["billing_review"]
    contract = order["order"]["contract"]
    require(same(current, resources["meter_delivery"]["order"]) and same(lookup, bill["delivery_lookup"])
            and same(contract, resources["contract"]) and current["durable_copies"] is None
            and current["run"].split("-")[0] != RUN and "issued_tracking" in lookup["missing"]
            and "client_readback" in lookup["missing"] and current["decision"] == "hold",
            "unbound application inquiry")
    # The volume name alone specifies neither the file identity requirement nor the consumed copy.
    policy = contract.get("meter_file_contract")
    missing = ["tracking_bound_readback", "consumed_size_and_digest", "application_receipt"]
    if policy not in TARGETS:
        missing.insert(0, "customer_file_contract")
    elif policy == "object":
        missing.append("original_object_binding")
    query = dict(run=lookup["run"], event=lookup["event"], delivery_lookup_sha256=fingerprint(lookup),
                 contract=policy, missing=missing, decision=current["decision"])
    return dict(**current, application_confirmed=None), query


def followup(resources):
    """Only the locally checked input has a reconstructed application result."""
    fork = resources["meter_fork"]["reference"]
    delivery = resources["meter_delivery"]["reference"]
    run, revision, digest = ORIGINAL
    require(fork["source"] == dict(run=run, revision=revision, archive_sha256=digest)
            and fork["status"] == delivery["status"] == "verified_isolated_cpu_replay"
            and fork["release"] is delivery["release"] is False
            and delivery["source"] == dict(run=DELIVERY_RUN, revision=DELIVERY_REV, archive_sha256=DELIVERY_PIN)
            and (delivery["archive_run"], delivery["archive_sha256"], delivery["archive_bytes"]) ==
                (run, digest, fork["archive_bytes"]) and delivery["application_receipts"] is None,
            "unrelated file delivery")
    pending, held = [], []
    for row in delivery["receipts"]:
        key = dict(seq=row["seq"], tracking=row["tracking"])
        if row["readback_bytes"] is None:
            require(row["first"] == row["replay"] == "hold", "posted without readback")
            held.append(key)
        else:
            require(row["readback_bytes"] == fork["archive_bytes"] and row["first"] == "posted"
                    and row["replay"] == "unchanged", "inconsistent readback")
            pending.append(key)
    require(len(pending) == delivery["complete"] and len(held) == delivery["held"]
            and len({item["tracking"] for item in delivery["receipts"]}) == delivery["consumed"],
            "incomplete delivery review")
    restored = fork["catchup"]
    local = dict(run=run, contract=REPLAY_CONTRACT, archive_sha256=digest, size=fork["archive_bytes"],
                 receiver_sha256=restored["receiver_sha256"], visits=restored["caught_up"][0],
                 events=restored["unique_events"], net_units=restored["total_net"])
    return local, dict(run=DELIVERY_RUN, request_application_receipt=pending, missing_copy=held)


def replay():
    data = json.loads(read_pinned(RUN, {"file-identity": PIN})["file-identity"])
    checked = audit(data, REV, RUN)
    decisions = {}
    for contract in TARGETS:
        proposal = data["proposals"][contract]["candidate"]
        permitted, unsafe = 0, []
        for event, row in zip(data["challenges"], rows(data["challenges"], contract)):
            if accepts(row, proposal):
                permitted += 1
                if event["delivered"][contract] is None:
                    unsafe.append(event["action"])
        require(len(unsafe) == checked["shifted"][contract]["false_accept"], "preflight decision changed")
        after, accepted = {}, 0
        for event in [*data["development"], *data["challenges"], data["extra"]]:
            result = verdict(contract, 4096, event["expected"], event["consumer"])
            require((result == "accepted") == (event["delivered"][contract] is not None),
                    "application result differs from consumer check")
            accepted += result == "accepted"
            if event["timing"] == "after":
                after[event["action"]] = result
        require(accepted == checked["checked_deliveries"][contract], "application total")
        decisions[contract] = dict(preflight_allowed=permitted, false_accepts=unsafe,
                                   after_check=after, accepted=accepted)
    return dict(status="verified_isolated_cpu_replay", sample_bytes=4096,
                cases=len(data["development"])+len(data["challenges"])+1,
                preflight_proposals=checked["decisions"], contracts=decisions)


def review(order, resources):
    current, query = pending_application(order, resources)
    local, follow = followup(resources)
    reference = dict(source=dict(run=RUN, revision=REV, archive_sha256=PIN), release=False)
    try:
        reference.update(replay())
    except (FileNotFoundError, ValueError) as error:
        reference.update(status="unverified", reason="missing" if isinstance(error, FileNotFoundError) else str(error))
        action = "verify_meter_identity_archive"
    else:
        tools = resources["tool_review"]
        unresolved = any(p["receipt"] is None and p["resend_allowed"] is False and p["action"] == "manual_review"
                         for p in resources["pending_tool_intents"])
        if tools["run"] == current["run"] and not tools["all_confirmed"] and unresolved:
            action = "review_recipient_authority"
        else:
            action = "await_site_receipts"
    return dict(order=current, local_replay=local, delivery_followup=follow,
                reference=reference, next_action=action), query
