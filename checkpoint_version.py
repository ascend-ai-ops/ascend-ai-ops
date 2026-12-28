"""Reconcile versioned checkpoint delivery with the decision at result submission."""
import json

from checkpoint_exhaustion import TRIAL_RUN
from checkpoint_retention import delivery_reference, subject
from manual_archive import RUN as FROZEN_RUN
from recovery_fence import fingerprint
from recovery_orders import read_pinned
from restart_review import require, same
from version_review import audit
from version_store import compare_copy, request_denial

RUN = "51355796003"
REVISION = "b8ec263fcfb13a85a2bccd48e66d8a3ed4e4074d"
PINS = {
    "journey": "e34718c8f6586a6a76b10dab83ab4e98faddb904512a7aa104cfd78cf9b5c2fd",
    "version-check": "a7c3045b440bf176ce7bec7b7ffa3b7818f60478c6b6ad72373d669c21d08c4d",
}


def replay(source, report, checked):
    lines = source["journey"]["lines"]
    files = [(r["size"], r["digest"]) for r in lines]
    original = [digest for _, digest in files]
    size = sum(length for length, _ in files)
    proofs = [{k: v for k, v in p.items() if k != "binding"} for p in source["proofs"]]
    state = dict(config=dict(scope=report["anchor"], proofs=proofs), ticket=None, used=False,
                 held=False, accepted=None, left=report["trail"][0]["left"])
    head, published = 1, original
    reads = {r["answer"]["challenge"]: r for r in report["reads"] if r["answer"] is not None}
    answers, batches, blocked, repairs = {}, {}, [], []
    for n, event in enumerate(report["trail"], 1):
        op, ticket = event["op"], event["ticket"]
        observed = event["observed"]
        if op in ("same", "different", "restore"):
            require(observed == head and event["head"] == head+1, "publication gap")
            published = event["publication"]
            if state["held"]:
                require(op == "restore" and published == original, "unverified repair")
                repairs.append(dict(record=n, from_generation=head, to_generation=head+1,
                                    remaining_reads=state["left"]))
                state["held"] = False
            head += 1
        elif op == "issue":
            require(not state["held"] and ticket["head"] == head == observed, "unsafe permit")
            state.update(ticket=ticket, used=False)
        elif op == "revoke":
            state["ticket"] = None
        elif op in ("fetch", "finish"):
            request = dict(ticket=ticket)
            if op == "finish":
                require(event["submission"] in answers, "submission without a received batch")
                request["answer"] = answers[event["submission"]]
            # The archive exposes generations, publication digests and two full rereads.
            # Size and content of returned bytes are checked at their recorded boundaries.
            denied = request_denial(state, op, request, event["at"], observed, observed == head)
            if not denied and op == "fetch" and published != original:
                denied = (422, "publication_mismatch")
            if denied:
                code, reason = denied
            elif op == "fetch":
                read = reads.get(ticket["challenge"])
                require(read and event["sent"] == size == sum(c["received"] for c in read["calls"]),
                        "missing or duplicated payload")
                result = fingerprint(read["answer"])
                require(result not in answers, "reused recovery result")
                answers[result] = read["answer"]
                state.update(used=True, left=state["left"]-1)
                batches[result] = dict(fetch_record=n, generation=head, permit_epoch=ticket["epoch"],
                                       received_bytes=size, remaining_reads=state["left"],
                                       compute_ns=read["compute_ns"])
                code, reason = 200, "delivered"
            else:
                check = event["recheck"]
                require(check is not None, "missing submission reread")
                matches, changed = compare_copy(files, check)
                batch = batches[event["submission"]]
                batch["reread"] = dict(size=check["size"], ns=check["ns"],
                                       mismatched_steps=[lines[i-1]["step"] for i in changed])
                if matches:
                    state["accepted"] = event["submission"]
                    code, reason = 200, "accepted"
                else:
                    state["held"] = True
                    code, reason = 422, "copy_mismatch"
            require(code == event["status"], "different storage decision")
            if code != 200:
                blocked.append(dict(record=n, operation=op, generation=head, observed=observed,
                                    permit_generation=ticket["head"], permit_epoch=ticket["epoch"],
                                    status=code, reason=reason))
            if op == "finish":
                batch = batches[event["submission"]]
                if "outcome" not in batch:
                    batch.update(submit_record=n, authority_epoch=event["epoch"], outcome=reason)
        else:
            # Fault injection changes no catalog metadata. Detect damage only at reread.
            require(op == "media_fault" and observed == head, "unknown storage event")
        require(event["head"] == head and all(state[k] == event[k] for k in ("used", "left", "held", "accepted")),
                "storage state diverged")

    rows = list(batches.values())
    require(len(rows) == checked["batches"] and sum(b["received_bytes"] for b in rows) == checked["transferred"]
            and [b["reread"]["ns"] for b in rows if "reread" in b] == checked["storage_recheck_ns"]
            and sum(b["outcome"] == "accepted" for b in rows) == checked["accepted"] == 1
            and state["accepted"] in batches and batches[state["accepted"]]["outcome"] == "accepted"
            and not state["held"] and state["left"] == checked["remaining"],
            "unreconciled storage outcome")
    return dict(records=len(report["trail"]), batches=rows, blocked=blocked, repairs=repairs,
                received_bytes=checked["transferred"], remaining_reads=state["left"],
                unaccepted_compute_ns=sum(b["compute_ns"] for b in rows if b["outcome"] != "accepted"),
                accepted_batches=checked["accepted"],
                accepted_generation=batches[state["accepted"]]["generation"], accepted_result=state["accepted"])


def reconcile(target, evidence):
    raw = evidence["journey"]
    source, report = json.loads(raw), json.loads(evidence["version-check"])
    checked = audit(raw, report, REVISION, RUN, PINS["journey"])
    delivery = delivery_reference(target, source)
    units = sum(r["units"] for r in source["receiver"]["events"])
    require(checked["release"] is False and not delivery["replay_added"]
            and delivery["verified_by_round"][-1] == len(source["proofs"])
            and units == sum(r["units"] for r in source["journey"]["lines"]), "unsettled source")
    return dict(status="verified_isolated_cpu_replay", source_net_units=units,
                source_replay_added=delivery["replay_added"], source_copy_bytes=delivery["received_bytes"],
                store=replay(source, report, checked), release=False)


def review(resources):
    target = subject(resources)
    previous = resources["checkpoint_candidate_exhaustion"]
    order, frozen, trial = previous["order"], previous["frozen_case"], previous["rehearsal"]
    retention = resources["checkpoint_retention"]
    storage = retention["contract_storage"]
    require(same(target, retention["subject"]) and all(order[k] == target[k] for k in ("run", "step", "volume"))
            and order["decision"] == retention["decision"] == "hold" and "retention_receipt" in storage["missing"]
            and frozen["source"]["run"] == FROZEN_RUN and trial["source"]["run"] == TRIAL_RUN
            and frozen["case_id"] == trial["case_id"] and frozen["replica_available"] is None
            and frozen["status"] == "manual_review" and trial["phase"] == "review_after_probe"
            and frozen["release"] is trial["release"] is order["download"] is order["migrate"] is False
            and len({RUN, FROZEN_RUN, TRIAL_RUN, target["run"].split("-")[0]}) == 4,
            "unbound storage review")
    current = dict(run=target["run"], step=target["step"], volume=target["volume"], decision=order["decision"],
                   generation=None, recoverable=None, stored_bytes=storage["retained_bytes"],
                   storage_due=storage["storage_due"], download=order["download"], resume=False,
                   repair=dict(verified_source=None, authorized=False, missing=["repair_source_receipt",
                                                                              "repair_authority"]),
                   missing=storage["missing"] + ["object_version_contract", "catalog_generation",
                                                 "object_generation", "submission_readback", "checkpoint_read_grant"])
    reference = dict(source=dict(run=RUN, revision=REVISION, sha256=PINS.copy()))
    try:
        reference.update(reconcile(target, read_pinned(RUN, PINS)))
    except (FileNotFoundError, ValueError) as error:
        reference.update(status="unverified", reason="missing" if isinstance(error, FileNotFoundError) else str(error))
        action = "verify_checkpoint_version_archive"
    else:
        released = resources["placement"]["training_return"]["lease"] == "released"
        action = "review_training_relay" if released and reference["store"]["accepted_result"] else "await_site_receipts"
    return dict(order=current, reference=reference, next_action=action)
