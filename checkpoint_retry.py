"""Explain one audited retry allowance without extending it to another order."""
from alarm_review import require, same
from checkpoint_routes import grant_turnover
from journey_budget import Controller, Stop
from journey_policy_replay import BUDGET_REVISION, BUDGET_RUN, BUDGET_SHA256, evidence, replay_window


def match_window(window, attempt, decision):
    """Compare outcomes only. Files, permits, clock and budget belong to their own run."""
    first, last, reply = attempt["first"], attempt["last"], attempt["reply"]
    observed = dict(step=attempt["step"], initial_frame=first["seq"], recheck_frame=last["seq"],
                    initial=first["decision"]["route"], rechecked=last["decision"]["route"],
                    armed=attempt["armed"], client_status=reply["status"] if reply else None,
                    repeat_status=reply["repeat"] if reply else None,
                    assessment=decision["action"], observed_bytes=decision["observed_bytes"])
    require(same(observed, {key: window[key] for key in observed}), "different checkpoint route outcome")


def restore_review(controller, flow):
    """A clean reload uses the same received files and a separate review allowance."""
    initial = controller.retries
    outcome = controller.retry_restore(flow["orders"], flow["first_restore"])
    first, clean, replay = (stage["books"]["verified"] for stage in flow["stages"][-3:])
    failed = [flow["lines"][step-1]["event"] for step in outcome["failed"]]
    require(same(outcome, flow["budget"]["restore"]) and failed == first["held"] == clean["added"]
            and not clean["held"] and not replay["added"] and clean["posted"] == replay["posted"],
            "restore review and credit differ")
    return dict(allowance=initial, **outcome, verified_before=len(first["posted"]),
                verified_after=len(clean["posted"]), replay_added=len(replay["added"]))


def reconcile(flow, target, history):
    lines, budget = flow["lines"], flow["budget"]
    controller = Controller(lines, flow["start"])
    require(all((r["run"], r["tenant"], r["order"]) == (BUDGET_RUN, target["tenant"], target["project"])
                for r in lines) and controller.cap == budget["cap"]
            and len(flow["attempts"]) == len(budget["decisions"]) == len(history["windows"]),
            "unbound retry manifest or window count")
    windows = []
    previous = None
    for attempt, recorded, prior in zip(flow["attempts"], budget["decisions"], history["windows"]):
        floor = controller.floor
        ledger = replay_window(controller, flow, attempt, recorded["epoch"])
        decision = controller.history[-1]
        require(same(decision, recorded), "retry debit or authorization differs")
        match_window(prior, attempt, decision)
        reserved = controller.undelivered_bytes
        row = dict(**decision, epoch_floor_before=floor, reserved_after=reserved,
                   extra_after=controller.balance-reserved)
        if ledger["grants"]:
            turnover, previous = grant_turnover(ledger, decision["seq"], previous)
            if turnover:
                row["prior_grant"] = turnover
        if decision["action"] == "advance":
            previous = None
        elif decision["action"] == "reissue":
            # The truncated file still needs a full copy, in addition to all later files.
            current = lines[controller.index]["size"]
            row["reserve_for_retry"] = current
            row["reserve_for_later_files"] = reserved - current
        windows.append(row)

    total = sum(r["size"] for r in lines)
    complete = sum(r["stored"]["size"] for r in flow["orders"])
    debited = sum(w["debit"] for w in windows)
    observed = sum(w["observed_bytes"] for w in windows)
    require(controller.index == len(lines) and total == complete == history["complete_bytes"]
            and observed == history["observed_bytes"] and debited + controller.balance == controller.cap,
            "unreconciled delivery or allowance")
    return dict(status="verified_simulation_only", matched_route_run=history["source"]["run"],
                cap_bytes=controller.cap, initial_extra_bytes=controller.cap-total,
                window_limit=controller.windows, per_file_limit=controller.step_windows,
                transfer_limit_ns=controller.transfer_ns,
                last_recheck_elapsed_ns=flow["attempts"][-1]["last"]["end"]-flow["start"],
                windows=windows, windows_left=controller.windows-controller.count,
                debited_bytes=debited, observed_bytes=observed, complete_bytes=complete,
                transfer_left_bytes=controller.balance, restore=restore_review(controller, flow),
                billable_bytes=None, release=False)


def review(resources):
    retention = resources["checkpoint_retention"]
    target = retention["subject"]
    routes = resources["checkpoint_routes"]
    order, history = routes["order"], routes["history"]
    require(order["run"] == target["run"] == resources["source"]["run"]
            and order["volume"] == target["volume"] and order["step"] == target["step"]
            and order["route"] is None and order["decision"] == "hold"
            and "checkpoint_read_grant" in order["missing"]
            and history["status"] == "verified_behavior_only" and history["retry_budget"] is None
            and history["source"] == retention["delivery_reference"]["source"]
            and len({order["run"].split("-")[0], history["source"]["run"], BUDGET_RUN}) == 3,
            "unbound order or borrowed retry budget")
    partial, = [w for w in history["windows"] if w["assessment"] == "reissue"]
    require(partial["grant"] == "used" and partial["repeat_status"] == 409,
            "unconfirmed prior permit consumption")
    current = dict(run=order["run"], volume=order["volume"], step=order["step"],
                   decision=order["decision"], transfer_left_bytes=None, restore_left=None,
                   missing=order["missing"] + ["transfer_allowance", "retry_limits", "restore_allowance"])
    reference = dict(source=dict(run=BUDGET_RUN, revision=BUDGET_REVISION, sha256=BUDGET_SHA256))
    try:
        reference.update(reconcile(evidence(), target, history))
    except (FileNotFoundError, ValueError, Stop) as error:
        reference.update(status="unverified", reason="missing" if isinstance(error, FileNotFoundError) else str(error))
        action = "verify_checkpoint_retry_archive"
    else:
        action = "review_checkpoint_budget_recovery" if reference["debited_bytes"] else "await_site_receipts"
    return dict(order=current, reference=reference, next_action=action)
