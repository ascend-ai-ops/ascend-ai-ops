"""Distinguish withdrawal, a customer reply and capacity eligible for another review."""
import reentry_evidence as evidence
from alarm_review import require, same
from checkpoint_retention import subject
from order_planning import confirmed_after_return
from order_returned_slot import locally_ready
from placement_handoff import training_return
from returned_slot_evidence import PIN as SLOT_PIN, RUN as SLOT_RUN
from returned_slot_review import measure
from training_receipts import statement


def current_order(order, resources):
    target = subject(resources)
    prior = resources["returned_slot"]
    slot, proof = prior["order"], prior["reference"]
    placement = resources["placement"]
    returned = placement["training_return"]
    track = order["planning"]["track"]
    final = track[-1]
    frame = placement["decisions"][final["name"]]
    require(slot["run"] == target["run"] == order["order"]["run"]
            and target["boot"] == order["state_audit"]["machine"]["boot"]
            and same(returned, training_return(order)) and "reentry" not in order
            and proof["source"]["run"] == SLOT_RUN+"-1" and proof["source"]["archive_sha256"] == SLOT_PIN
            and proof["status"] == "verified_isolated_cpu_replay" and proof["release"] is False
            and proof["ordinary_budget_ns"] == resources["meter_takeover"]["order"]["ordinary_budget_ns"]
            and slot["customer_units"] == resources["training_review"]["net_units"]
            and slot["decision"] == resources["trial"]["admission"]["mode"] == "hold"
            and slot["trial_slots"] == frame["trial_slots"] == 0
            and frame["unassigned_slots"] == slot["reviewable_slots"] and resources["read_only"] is True,
            "unbound reentry decision")
    reviews = {row["name"]: placement["decisions"][row["name"]]["reviewable_slots"]
               for row in track if row["start"] >= returned["released_plan_start_ns"]}
    require([k for k, slots in reviews.items() if slots] == [final["name"]], "premature slot reuse")
    return dict(run=target["run"], event=target["event"], customer_units=slot["customer_units"],
                commit_to_exit_and_free_observed_ns=returned["commit_to_observation_ns"],
                commit_to_review_ns=final["start"]-returned["commit_ack_ns"], reviewable_slots=reviews,
                trial_slots=frame["trial_slots"], decision=slot["decision"])


def service_window(data, row, stats, budget):
    steps = row["slice"]["steps"]
    arrival, receipt, end = row["arrival"], row["receipt"], row["returned"]["end"]

    def running(at):
        return next((i for i, (a, b) in enumerate(steps, 1) if a <= at < b), None)

    active = running(arrival)
    require(active is not None and active == running(row["stop"])
            and stats["finished_after_stop"] == stats["after_stop"] + 1,
            "withdrawals at different update boundaries")
    # Count each planned arrival once, including replies that cross a boundary.
    full = measure(data, arrival, end, budget_ns=budget)
    tail = measure(data, receipt, end, budget_ns=budget)
    require(full["calls"] == stats["service"]["calls"] + tail["calls"]
            and stats["completion_ns"] + end - receipt == stats["confirmed_ns"], "lost return interval")
    return dict(active_step=active, new_steps_after_stop_request=stats["after_stop"],
                next_slice=row["slice"]["denial"], stop_wait_ns=stats["stop_wait_ns"],
                arrival_to_receipt_ns=stats["completion_ns"], receipt_to_confirmation_ns=end-receipt,
                arrival_to_confirmation_ns=stats["confirmed_ns"], all_arrivals=full, after_receipt=tail,
                protected_requests=sum(len(a[6]) for a in data["alarms"] if a[2] < end and a[5] > arrival))


def next_review(row, points, next_start, archive_end):
    """Apply the same placement gate at each observed boundary of this occupation."""
    end = row["returned"]["end"]
    epoch = int(row["returned"]["epoch"][0]) + 1

    def eligible(now):
        return confirmed_after_return(points, now, end, row["returned"]["free"], start_epoch=epoch)

    as_of = archive_end if next_start is None else next_start
    frames = [p for p in points if end < p["at"] <= as_of]
    candidate = eligible(as_of)
    require(not frames or not eligible(frames[0]["at"]), "one sample allowed reuse")
    require(next_start is None or candidate, "missing fresh observations for next allocation")
    return dict(reviewable_at_receipt=eligible(row["receipt"]), reviewable_at_confirmation=eligible(end),
                next_review_epochs=[int(p["epoch"][0]) for p in frames],
                next_slot_review="candidate" if candidate else "hold",
                confirmation_to_next_start_ns=None if next_start is None else next_start-end)


def site_review(data, report, change, budget):
    trial = data["reentry"]
    first, second = trial["rounds"]
    returned = training_return(data)
    events, history = statement(data["order"], data["steps"], data["leases"], data["order"]["run"])
    billed = {r["line"]["owner"] for r in events.values()}
    require(locally_ready(data, returned, first["start"]) and report["release"] is False
            and history[-1]["net_units"] == report["charged"] and change["comparable"]
            and all(r[role]["pid"] not in billed for r in trial["rounds"] for role in ("worker", "customer")),
            "unconfirmed initial slot or mixed customer bill")

    # Reuse the order scheduler with the latest return as the new observation boundary.
    # The second return has no subsequent pair in this archive.
    points = data["planning"]["readings"] + trial["fresh"]
    methods = {}
    for row, next_start in ((first, second["start"]), (second, None)):
        method = row["method"]
        result = service_window(data, row, report["methods"][method], budget)
        require(row["held"]["free"] == returned["free_before"] and row["returned"]["free"] == returned["free_after"],
                "changed online reservation")
        result.update(next_review(row, points, next_start, data["stop_ns"]))
        methods[method] = result

    a, b = (methods[m] for m in ("slice", "update"))
    require(a["active_step"] == b["active_step"], "unmatched arrival steps")
    delay = b["arrival_to_confirmation_ns"] - a["arrival_to_confirmation_ns"]
    return dict(boot=trial["host"], customer_units=history[-1]["net_units"], methods=methods,
                alarm_late=report["late"], update_vs_slice=dict(
                    fewer_new_steps=change["extra_work_saved"], stop_saved_ns=change["stop_saved_ns"],
                    receipt_saved_ns=change["customer_saved_ns"], confirmation_delay_ns=delay,
                    receipt_window_p95_change_ns=change["p95_change_ns"],
                    full_window_p95_change_ns=b["all_arrivals"]["p95_ns"]-a["all_arrivals"]["p95_ns"]))


def review(order, resources):
    current = current_order(order, resources)
    prior = resources["returned_slot"]["reference"]
    budget = prior["ordinary_budget_ns"]
    reference = dict(source=dict(run=evidence.RUN+"-1", revision=evidence.REV, archive_sha256=evidence.PIN),
                     release=False)
    try:
        archives = evidence.load()
        reports = evidence.replay(archives)
        comparison = evidence.compare(reports)
        sites = {k: site_review(archives["order-"+k], report, comparison["sites"][k], budget)
                 for k, report in reports.items()}
        used = {resources["source"]["boot"], *(s["boot"] for s in prior["sites"].values())}
        require(reference["source"]["run"] not in (current["run"], prior["source"]["run"])
                and all(s["boot"] not in used for s in sites.values()) and comparison["release"] is False,
                "reused slot evidence")
        reference.update(status="verified_isolated_cpu_replay", ordinary_budget_ns=budget, sites=sites)
    except (FileNotFoundError, ValueError) as error:
        reference.update(status="unverified", reason="missing" if isinstance(error, FileNotFoundError) else str(error))
        action = "verify_slot_reentry_archive"
    else:
        if any(s["alarm_late"] or any(m["all_arrivals"]["late"] for m in s["methods"].values())
               for s in sites.values()):
            action = "review_service_continuity"
        else:
            action = "review_slot_reclaim"
    return dict(order=current, reference=reference, next_action=action)
