"""Read-only takeover decisions for the independently archived single-host order."""
from alarm_review import require, same
from checkpoint_retry import restore_review
from durable_budget import fingerprint, settlement_event
from journey_budget import Controller, Stop
from journey_policy_replay import BUDGET_RUN
from receipt_questions import (RECOVERY_REVISION, RECOVERY_RUN, RECOVERY_SHA256,
                               audited_source, conflicts)


def recovery_action(operation):
    """Use persisted state after exit. A timeout alone cannot clear an obligation."""
    state = operation["status"]
    if operation["op"] == "restore":
        return "review_unclaimed_restore" if state["restore_left"] else "verify_proof_only"
    if state["phase"] == "reserved":
        return "claim_original_window"
    if state["phase"] in ("dispatched", "observed"):
        return "reconcile_only"
    require(state["phase"] == "idle" and state["held"] == 0, "unknown recovery state")
    return "recheck_admission" if operation["op"] == "reserve" else "keep_committed_result"


def replay_window(controller, flow, slot, attempt, operations):
    item = slot["intent"]
    n = item["n"]
    line = flow["lines"][attempt["step"]-1]
    controller.admit(line, item["epoch"], item["allowed"], item["tick"])
    preview = dict(attempt, reply=None)
    first = preview["first"]
    side = first["decision"]["route"]
    ledger = dict(trace=[], grants=[])
    if side:
        log = flow["endpoints"][line["step"]-1]["logs"][side]
        ledger = {key: [r for r in log[key] if r[0] <= first["seq"]] for key in ledger}
    require(slot["preview"] == fingerprint(preview) and item["event"] == line["event"],
            "observation does not match reserved event")

    dispatch, = [o for o in operations if o["op"] == "dispatch" and len(o["exits"]) == 2]
    pending = dispatch["status"]
    row = dict(window=n, step=line["step"], epoch=item["epoch"], dispatch_owner=slot["owner"],
               held_at_dispatch_bytes=pending["held"])
    committed = None
    for op in operations:
        state = op["status"]
        if op["cut"]:
            row["exit"] = dict(operation=op["op"], cut=op["cut"], phase=state["phase"],
                               held_bytes=state["held"], available_bytes=state["available"],
                               action=recovery_action(op))
        if len(op["exits"]) != 1:
            continue
        pid, code, note = op["exits"][0]
        if code == 42:
            require(same(state, committed or pending), "rejection changed reservation")
            if committed is None and op["op"] == "settle":
                # Only endpoint evidence was visible here. Never borrow the later receipt.
                try:
                    settlement_event(item, preview, None, ledger)
                except Stop as error:
                    require(str(error) == note, "different reason for pending settlement")
                else:
                    raise ValueError("settled without customer receipt")
            row.setdefault("rejected", []).append(note)
        elif op["op"] == "settle" and op["cut"] == "during":
            require(same(state, pending), "uncommitted settlement changed reservation")
        elif op["op"] == "settle":
            require(committed is None and state["phase"] == "idle" and state["held"] == 0,
                    "duplicate or incomplete settlement")
            committed = state
            row["settlement_owner"] = pid

    require(committed is not None and pending["available"] + pending["held"] == controller.balance,
            "missing settlement or lost reservation")
    receipt = dict(intent=item, reply=attempt["reply"]) if preview["armed"] else None
    require(slot["evidence"] == fingerprint(dict(receipt=receipt, ledger=ledger)), "unbound receipts")
    event = settlement_event(item, preview, receipt, ledger)
    controller.finish(event, ledger, flow["prefix"])
    decision = controller.history[-1]
    released = committed["available"] - pending["available"]
    require(same(decision, flow["budget"]["decisions"][n-1])
            and released >= 0 and released + decision["debit"] == pending["held"]
            and committed["available"] == controller.balance and committed["completed"] == controller.index
            and committed["floor"] == controller.floor, "different committed outcome")
    return dict(**row, outcome=decision["action"], debit_bytes=decision["debit"], released_bytes=released,
                available_after_bytes=controller.balance, completed=controller.index, epoch_floor=controller.floor)


def reconcile(flow, audit, target, retry):
    log = flow["failover"]
    controller = Controller(flow["lines"], flow["start"])
    require(all((r["run"], r["tenant"], r["order"]) == (RECOVERY_RUN, target["tenant"], target["project"])
                for r in flow["lines"]) and controller.cap == flow["budget"]["cap"]
            and len(log["windows"]) == len(retry["windows"]) == len(flow["attempts"]),
            "different recovery manifest or window count")
    windows = []
    for slot, attempt, prior in zip(log["windows"], flow["attempts"], retry["windows"]):
        ops = [o for o in log["operations"] if o["n"] == slot["intent"]["n"]]
        windows.append(replay_window(controller, flow, slot, attempt, ops))
        # Match the incident pattern only. Never carry forward an epoch, lease or balance.
        require(all(prior[k] == controller.history[-1][k] for k in ("seq", "step", "action", "observed_bytes")),
                "different retry incident")

    rolled_back, saved, denied = [o for o in log["operations"] if o["op"] == "restore"]
    restore = restore_review(controller, flow)
    require(rolled_back["status"]["restore_left"] == restore["allowance"]
            and saved["status"]["restore_left"] == restore["left"] and same(saved["status"], denied["status"])
            and restore["verified_after"] == len(flow["lines"]) == controller.index
            and sum(r["units"] for r in flow["lines"]) == audit["units"] and audit["release"] is False,
            "recovery proof or metering differs")
    restore.update(owner=log["recovery_owner"], during_exit=recovery_action(rolled_back),
                   after_exit=recovery_action(saved), repeat_rejected=denied["exits"][0][1] == 42)
    pair, = conflicts(flow)
    outcomes = [controller.history[n-1] for n in pair["windows"]]
    require([d["action"] for d in outcomes] == ["reissue", "advance"], "unmatched receipt gap")
    contrast = dict(windows=pair["windows"], event=flow["lines"][outcomes[0]["step"]-1]["event"],
                    route=pair["route"], endpoint_marks=pair["marks"],
                    observed_bytes=[d["observed_bytes"] for d in outcomes],
                    complete=[d["action"] == "advance" for d in outcomes])
    return dict(status="verified_single_host_simulation", matched_retry_run=retry["source"]["run"],
                controller_crashes=audit["controller_crashes"], denied_workers=audit["denied_workers"],
                contests=audit["contests"], windows=windows, debited_bytes=controller.cap-controller.balance,
                held_bytes=saved["status"]["held"], available_bytes=controller.balance,
                receipt_comparison=contrast, restore=restore, simulated_net_units=audit["units"], release=False)


def review(resources):
    target = resources["checkpoint_retention"]["subject"]
    retry = resources["checkpoint_retry_budget"]
    order, prior = retry["order"], retry["reference"]
    require(order["run"] == target["run"] == resources["source"]["run"]
            and order["step"] == target["step"] and order["volume"] == target["volume"]
            and order["decision"] == "hold" and order["transfer_left_bytes"] is order["restore_left"] is None
            and prior["status"] == "verified_simulation_only" and prior["source"]["run"] == BUDGET_RUN
            and prior["release"] is False and order["run"].split("-")[0] not in (BUDGET_RUN, RECOVERY_RUN),
            "unbound recovery or inherited allowance")
    current = dict(run=order["run"], step=order["step"], volume=order["volume"], decision=order["decision"],
                   held_bytes=None, redispatch=False, release_reservation=False,
                   missing=["authoritative_budget_ledger", "dispatch_intent", "endpoint_grant_log",
                            "customer_receipt", "takeover_authority"])
    reference = dict(source=dict(run=RECOVERY_RUN, revision=RECOVERY_REVISION, sha256=RECOVERY_SHA256))
    try:
        flow, audit = audited_source()
        reference.update(reconcile(flow, audit, target, prior))
    except (FileNotFoundError, ValueError, Stop) as error:
        reference.update(status="unverified", reason="missing" if isinstance(error, FileNotFoundError) else str(error))
        action = "verify_checkpoint_recovery_archive"
    else:
        complete = (not reference["held_bytes"] and reference["restore"]["repeat_rejected"]
                    and reference["restore"]["verified_after"] == len(flow["lines"]))
        action = "review_checkpoint_replacement" if complete else "await_site_receipts"
    return dict(order=current, reference=reference, next_action=action)
