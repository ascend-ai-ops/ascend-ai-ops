"""Reconcile archived gateway incidents without attributing them to a local order."""
from hashlib import sha256
import json
from pathlib import Path

from alarm_review import require
from dispute_review import audit as audit_dispute
from gateway_audit import DIGESTS, RUN, receipt
from restart_audit import DIGEST as RESTART_SHA256, RUN as RESTART_RUN, read_restart, reconcile
from usage_audit import audit_usage


DISPUTE_RUN = "51193326642"
DISPUTE_SHA256 = "c54975d63a187d83e982ce51e8c3b57d5220c50f029385a2a0754009f798cde4"


def gateway_incident(history):
    """Follow the same writer ledger through replacement, late proof and freeze."""
    revision = history["source"]["revision"]
    restart = read_restart()
    recovery = reconcile(restart, receipt("proxy"), revision)
    batch = receipt("settlement")
    bill = audit_usage(batch, restart, revision)
    route, trace = restart["before"]
    require(recovery["unresolved"] == bill["disputed"] == [trace]
            and trace != history["pending_at_takeover"], "unrelated gateway dispute")
    rid = trace.split("/")[1]
    row, = [r for r in restart["rows"] if r[0] == rid]
    proof, = [p for p in batch["proof"] if p[0] == trace]
    units, = [u for key, u, _ in batch["usage"] if key == rid]
    first, pending, posted, replay, hold, old, renew, reused, active = batch["actions"]
    conflict, posting, denied, final = batch["freeze"]
    require(len(first) == recovery["known"] == bill["recorded"] - units
            and bill["invoice"] == "hold" and bill["release"] is False,
            "unreconciled late posting")
    return dict(
        status="verified_behavior_only", trace=trace, route=route,
        interruption=dict(http=restart["interrupted"], original_end=row[4], original_label=row[5],
                          backend_deliveries=batch["backend"].count([route, trace]),
                          post_restart_candidates=recovery["post_restart_candidates"], resend=False),
        metering=dict(initial_postings=len(first), renewal_without_proof=pending, late_label=proof[3],
                      posting=posted, late_units=units, replay=replay, recorded_synthetic_units=bill["recorded"]),
        renewal=dict(before=hold, stale=old, approval=renew, reuse=reused, after=active,
                     candidate_traces=[w+"/"+key for w, key, _, reply in batch["resumed"]
                                       if reply["revision"] == route]),
        dispute=dict(conflicting_label=batch["conflict"][3], result=conflict, posting=posting,
                     renewal=denied, epoch=final[0], state=final[1],
                     stable_after_freeze=sum(r[3]["revision"] == "stable" for r in batch["held"])),
        invoice=bill["invoice"], release=bill["release"])


def reversals(gateway):
    """The three independently audited snapshots are alternatives, never cumulative."""
    raw = Path(__file__).with_name("examples").joinpath(f"dispute-{DISPUTE_RUN}.json").read_bytes()
    require(sha256(raw).hexdigest() == DISPUTE_SHA256, "changed dispute archive")
    data = json.loads(raw)
    source = gateway["source"]
    cases = audit_dispute(data, source_run=source["run"], source_digest=source["sha256"]["settlement"])
    original = gateway["metering"]["recorded_synthetic_units"]
    for mode, result in cases.items():
        ledger = data[mode]["final"]
        batch, = ledger["batch"]
        delta = sum(row[2] for row in ledger["adjustments"])
        require(batch[2] == gateway["trace"] and batch[4] == gateway["dispute"]["epoch"]
                and result["net"] == original + delta and result["invoice"] == gateway["invoice"]
                and result["release"] is False, "unbound or released dispute")
        result["adjustment"] = delta
    return dict(status="verified_simulation_only", cases=cases, selected_case=None)


def review(site, report, endpoint, cutover, training):
    run = report["run"]
    delivery, usage = endpoint["local_delivery"], report["inference"]
    require(run == site["run"] == cutover["run"] == endpoint["run"] == training["run"]
            and endpoint["tenant"] == training["tenant"]
            and endpoint["project"] == report["order"] == training["project"]
            and delivery["actor"] == cutover["actor"] and usage["scope"] == "local-ray-client"
            and all(delivery[k] == usage[k] for k in ("scope", "batches", "commands", "input_tokens", "output_tokens"))
            and training["net_units"] == report["billed_steps"] and training["status"] == "matched"
            and endpoint["decision"] == "hold" and endpoint["external_billable_units"] is None,
            "unbound order or external billing claim")
    history = cutover["serving_history"]
    source = history["source"]
    require(history["status"] == "verified_behavior_only" and history["release"] is False
            and source["run"] == endpoint["settlement_reference"] == RESTART_RUN == RUN
            and source["run"] != run.split("-")[0]
            and source["revision"] == site["sources"]["serving-source"]
            and source["sha256"]["proxy"] == DIGESTS["proxy"], "unbound gateway history")
    pins = dict(proxy=DIGESTS["proxy"], recovery=RESTART_SHA256, settlement=DIGESTS["settlement"])
    gateway = dict(source=dict(run=RUN, revision=source["revision"], sha256=pins),
                   status="unverified", invoice="hold", release=False)
    order = dict(run=run, tenant=endpoint["tenant"], project=endpoint["project"],
                 local_commands=delivery["commands"], training_steps=training["net_units"],
                 external_billable_units=endpoint["external_billable_units"], external_invoice=endpoint["decision"])
    result = dict(order=order, gateway=gateway)
    try:
        gateway.update(gateway_incident(history))
    except (FileNotFoundError, ValueError) as error:
        gateway["reason"] = "missing" if isinstance(error, FileNotFoundError) else str(error)
        return result
    reversal = dict(source=dict(run=DISPUTE_RUN, sha256=DISPUTE_SHA256), status="unverified")
    result["reversal"] = reversal
    try:
        reversal.update(reversals(gateway))
    except (FileNotFoundError, ValueError) as error:
        reversal["reason"] = "missing" if isinstance(error, FileNotFoundError) else str(error)
    return result
