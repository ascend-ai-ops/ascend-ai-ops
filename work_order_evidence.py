"""Read-only handoff for the queued repair on 52215406551-1. No ticket client or ledger writes."""
import re

from alarm_review import require, same
from cut_review import fingerprint
from order_recipient import duty_handoff, pending_inquiry
from recipient_review import probe_answer, sealed_inventory
from volume_charges import identifier


def original_batch(tools, lookup, request):
    """The export omitted the repair asset. Only the independent original can supply it."""
    body = request.get("order") if type(request) is dict else None
    require(type(body) is list and len(body) == 7 and identifier(body[5]), "original_request_asset")
    run, epoch = lookup["run"], lookup["issued_epoch"]
    tenant, project, key = lookup["key"]
    expected = [tenant, project, key, epoch, lookup["version"], body[5], run]
    require(same(request, dict(lookup_sha256=fingerprint(lookup), order=expected)), "original_request")
    # pending_inquiry reconciled all exported intents. The other first-generation request
    # already has a ticket. Its absence from a newly hashed manifest invalidates the cut.
    prior, = [r for r in tools["confirmed"] if r["epoch"] == epoch]
    require(prior["request"] == "prior", "unexpected original batch")
    sibling = [tenant, project, prior["request"], epoch, prior["version"], prior["ticket_asset"], run]
    return [sibling, expected], prior["receipt"]


def check_registration(order, lookup, batch, registration):
    """In the pinned run the first resource snapshot precedes OrderFlow.open."""
    require(type(registration) is dict, "recipient_registration")
    instance, store = registration.get("instance"), registration.get("store")
    at = registration.get("registered_ns")
    require(type(instance) is str and re.fullmatch("[a-f0-9]{64}", instance)
            and type(store) is str and re.fullmatch("[a-f0-9]{32}", store)
            and type(at) is int and 0 < at < order["states"][0]["at"], "recipient_registration")
    scope = [*lookup["key"][:2], lookup["issued_epoch"]]
    require(same(registration, dict(run=lookup["run"], scope=scope, store=store, instance=instance,
                                    boot=order["state_audit"]["machine"]["boot"], registered_ns=at,
                                    batch_sha256=fingerprint(batch))), "registered_batch")


def check_seal(order, registration, first, manifest, batch, prior_ticket):
    """The independent first seal must preexist any corroborating read from a copy."""
    rows = manifest.get("rows") if type(manifest) is dict else None
    require(type(rows) is list and len(rows) == len(batch)
            and all(type(row) is list and len(row) == 3 for row in rows), "sealed_inventory")
    ticket = rows[1][2]
    require(ticket is None or (type(ticket) is int and ticket > 0
                               and all(ticket != row[0] for row in order["order"]["tickets"])),
            "unrelated_or_reused_ticket")
    expected = sealed_inventory(registration["store"], registration["scope"], batch, [prior_ticket, ticket])
    require(same(manifest, expected), "sealed_inventory")
    require(same(first, dict(registration_sha256=fingerprint(registration), instance=registration["instance"],
                             seal=expected["seal"])), "original_batch_seal")
    return ticket


def review(order, resources, independent, receipts):
    tools = resources["tool_review"]
    current, lookup = pending_inquiry(order, resources)
    duty = duty_handoff(order, current, lookup)
    require(lookup["run"] == "52215406551-1" and lookup["key"] == ["blue", "train-1", "repair"]
            and lookup["issued_epoch"] == 1 and lookup["version"] == "v1"
            and same(lookup, tools["recipient_lookup"]) and same(duty, tools["duty_handoff"])
            and same(current, resources["recipient_authority"]["order"]), "unbound work order")
    result = dict(review_mode="offline_synthetic_order", run=lookup["run"], key=lookup["key"],
                  version=lookup["version"], issued_epoch=lookup["issued_epoch"],
                  source_order_sha256=lookup["source_order_sha256"], intent_sha256=lookup["intent_sha256"],
                  lookup_sha256=duty["lookup_sha256"], duty_handoff_sha256=fingerprint(duty),
                  excluded_receipts=current["excluded_receipts"], asset=None, ticket=None, proved_absent=None,
                  status="unknown", missing=[], conflicts=[], next_action=duty["action"],
                  authenticity_verified=False, work_order_decision=None, decision="hold",
                  resend_allowed=False, cancel_allowed=False, post_allowed=False, release=False)
    try:
        require(type(independent) is dict and set(independent) <= {"request", "registration", "first_seal"}
                and type(receipts) is dict and set(receipts) <= {"manifest", "probe"}, "work_order_evidence")
        request, registration = independent.get("request"), independent.get("registration")
        first, manifest, probe = independent.get("first_seal"), receipts.get("manifest"), receipts.get("probe")
        if type(probe) is dict and probe.get("status") in ("no_reply", "unknown", "unavailable"):
            probe = None
        for name, record in (("original_request_asset", request), ("registered_recipient_instance", registration),
                             ("original_batch_seal", first), ("sealed_inventory", manifest),
                             ("matching_recipient_probe", probe)):
            if record is None:
                result["missing"].append(name)
        if request is None:
            return result
        batch, prior_ticket = original_batch(tools, lookup, request)
        if registration is None:
            return result
        check_registration(order, lookup, batch, registration)
        result.update(asset=batch[1][5], request_sha256=fingerprint(batch[1]), store=registration["store"],
                      original_instance=registration["instance"], registered_ns=registration["registered_ns"])
        if first is None or manifest is None:
            return result
        ticket = check_seal(order, registration, first, manifest, batch, prior_ticket)
        result.update(seal=first["seal"], inventory_count=len(batch))
        if probe is None:
            result["next_action"] = "obtain_matching_recipient_probe"
            return result
        require(same(probe, probe_answer(registration["store"], batch[1], ticket, first["seal"])),
                "matching_recipient_probe")
    except ValueError as error:
        result.update(status="dispute", conflicts=[str(error)], next_action="resolve_work_order_dispute")
        return result

    result.update(status=probe["status"], ticket=ticket, proved_absent=ticket is None,
                  next_action="review_work_order_absence" if ticket is None else "review_existing_ticket")
    return result
