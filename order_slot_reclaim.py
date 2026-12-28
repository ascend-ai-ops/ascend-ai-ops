"""Reconcile interrupted training with the scheduler, durable progress and the bill."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

from alarm_review import require
from checkpoint_retention import subject
from lease_bill import Line, settle_reclaim
from placement_handoff import resume_point
from reclaim_review import audit, released
from reentry_evidence import PIN as REENTRY_PIN, RUN as REENTRY_RUN
from tenant_drill import JOB

RUN = "51050542272"
REV = "dde3d879cc09c21ad5f731710797ef3e0a8dcb5e"
PIN = "4b509936c3a90289447cf68046d09b14e2ba1280aea9fca2a572b2e0ab8b9e3f"


def load():
    raw = Path(__file__).with_name("examples").joinpath(f"reclaim-{RUN}.json").read_bytes()
    require(sha256(raw).hexdigest() == PIN, "changed reclaim archive")
    return json.loads(raw)


def completed_order(order, resources):
    target = subject(resources)
    prior = resources["slot_reentry"]
    proof = prior["reference"]
    relay = resources["training_relay"]
    local = relay["local"]
    progress = local["first_progress"]
    training = resources["training_review"]
    adjustment = training["adjustment"]
    decisions = resources["placement"]["decisions"]
    (frame, plan), = [(k, d["training"]) for k, d in decisions.items()
                      if d.get("training", {}).get("action") == "resume"]
    side, exited = order["states"][1:3]
    require(prior["order"]["run"] == target["run"] == order["order"]["run"] == relay["order"]["run"]
            and target["boot"] == order["state_audit"]["machine"]["boot"]
            and target["event"] == prior["order"]["event"] and target["run"].split("-")[0] != RUN
            and proof["source"]["run"] == REENTRY_RUN+"-1" and proof["source"]["archive_sha256"] == REENTRY_PIN
            and proof["status"] == "verified_isolated_cpu_replay" and proof["release"] is False
            and prior["order"]["decision"] == "hold" and prior["order"]["trial_slots"] == 0
            and resources["read_only"] is True and resources["resource_closeout"]["job"] == "finished"
            and relay["order"]["resume"] is relay["order"]["issue_lease"] is False,
            "unbound slot reclamation")
    require(side["owner"] == exited["owner"] == adjustment["owner"] and side["alive"] is True
            and exited["at"] == local["close_bounds_ns"][0] and order["early"] == "held"
            and order["stale"] == "denied" and order["leases"] == [local["source_lease"], local["target_lease"]]
            and plan["from_step"] == progress["from_step"] and plan["epoch"] == progress["epoch"]
            and plan["next_step"] == progress["step"] == adjustment["step"]
            and not plan["prepared_committed"] and adjustment["write_status"] == "denied"
            and progress["old_step_units"] == 0 and progress["new_step_units"] == 1
            and target["step"] == prior["order"]["customer_units"] == training["net_units"],
            "scheduled recovery differs from the accepted charge")
    return dict(run=target["run"], decision=prior["order"]["decision"], issue_lease=relay["order"]["issue_lease"],
                completed_step=target["step"], customer_units=training["net_units"],
                peer_exit_free=side["free"], training_exit_free=exited["free"],
                observation_gap_ns=exited["at"]-side["at"], early_lease=order["early"], stale_read=order["stale"],
                resume_frame=frame, first_resumed_step=plan["next_step"], owner=progress["owner"], epoch=plan["epoch"],
                reversed_event=progress["reversed_event"], correction_event=adjustment["reversal_event"],
                credited_event=progress["credited_event"],
                same_step_digest=adjustment["attempted_sha256"] == progress["checkpoint_sha256"])


def late_meter(data, row, plan):
    """Synthetic, case-scoped feed. Initially attribute every unacknowledged step to the replacement."""
    case, prepared = row["case"], row["prepared"]
    old, new = row["owners"]
    scope = f"{RUN}/{case}"
    lines = [Line(f"item-{n}", JOB.tenant, JOB.number, scope, n, old if n < prepared else new, 1)
             for n, *_ in row["steps"]]
    assumed = lines[prepared-1]
    late = replace(assumed, event="old-meter", owner=old)
    kept, wrong = (late, assumed) if plan["prepared_committed"] else (assumed, late)
    credit = replace(wrong, event="credit", units=-1, reverses=wrong.event)

    def settle(history):
        return settle_reclaim(data, REV, RUN, case, history)

    initial = settle(lines)
    conflict = settle(lines + [late])
    # Re-delivering both events must leave the same four durable updates.
    history = lines + [late, credit]*2
    final = settle(history)
    net = sum(line.units for line in {line.event: line for line in history}.values())
    require(conflict == "pending" and final == "matched" and net == len(row["steps"])
            and kept.owner == row["steps"][prepared-1][1],
            "late charge does not reconcile to durable progress")
    return dict(scope=scope, initial=initial, after_late=conflict, reverse=credit.reverses,
                retained_event=kept.event, retained_owner=kept.owner, after_replay=final, net_units=net)


def case_review(data, row, checked):
    lease, successor = row["leases"]
    polls = row["old_exit"]["polls"]
    owner = lease[0]
    cpu = next(p["elapsed_ns"] for p in polls if p["cpu"] == 1)
    gone = next(p["elapsed_ns"] for p in polls if not p["alive"])
    joint = checked["old_exit_ns"]
    # The final ledger can confirm the decision, but its successor rows cannot select the step.
    prefix = row["steps"][:row["durable"]]
    plan = resume_point(lease, prefix, row["prepared"], returned=released(owner, polls))
    require(plan and plan["from_step"] == checked["restored"] and plan["next_step"] == row["resumed"][0]
            and not released(owner, polls[:-1]) and joint > min(cpu, gone)
            and row["steps"][plan["next_step"]-1][1:3] == successor[:2],
            "premature replacement or incorrect progress")
    return dict(terminal=row["terminal"], old_lease=lease, new_lease=successor, prepared_step=row["prepared"],
                cpu_free_ns=cpu, process_gone_ns=gone, joint_observation_ns=joint,
                premature_by_ns=joint-min(cpu, gone), early_lease_blocked=row["blocked"], stale_read=row["stale"],
                recovery=plan, resumed=row["resumed"], effective_steps=checked["effective"],
                simulated_meter=late_meter(data, row, plan))


def review(order, resources):
    current = completed_order(order, resources)
    reference = dict(source=dict(run=RUN, revision=REV, archive_sha256=PIN), release=False)
    try:
        data = load()
        checked = audit(data, REV)
        cases = {r["case"]: case_review(data, r, checked[r["case"]]) for r in data["runs"]}
        reference.update(status="verified_isolated_cpu_replay", cluster_cpu=data["cluster_cpu"], cases=cases)
    except (FileNotFoundError, ValueError) as error:
        reference.update(status="unverified", reason="missing" if isinstance(error, FileNotFoundError) else str(error))
        action = "verify_slot_reclaim_archive"
    else:
        action = ("review_checkpoint_publication" if "storage" in resources["resource_closeout"]["missing_receipts"]
                  else "await_site_receipts")
    return dict(order=current, reference=reference, next_action=action)
