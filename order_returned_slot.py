"""Keep a released Ray slot distinct from a trial allocation and a provider release."""
from alarm_review import require, same
from checkpoint_retention import subject
from placement_handoff import training_return
from remote_evidence import KEY as REMOTE, PIN as REMOTE_PIN
from returned_slot_evidence import PIN, REV, RUN, load, replay
from returned_slot_review import measure
from slot_gate import Gate, LIMIT as STEP_LIMIT, SLICE, TTL_NS, ready
from training_receipts import statement


def locally_ready(data, returned, now):
    """Evaluate the lab's short observation window at its own decision time."""
    plan = data["planning"]
    final = plan["track"][-1]
    closed = bool(data["leases"]) and all(state == "released" for _, _, state in data["leases"])
    return (returned["released_plan_end_ns"] < plan["readings"][0]["at"] and final["end"] <= now
            and final["free"] == returned["free_after"] == [2, 1, 0]
            and ready(tuple(final["policy"]), closed, final["returning"], final, plan["readings"], now))


def allocation(order, resources):
    target = subject(resources)
    prior = resources["remote_post"]
    closeout, placement = resources["resource_closeout"], resources["placement"]
    billing, trial = closeout["billing_review"], resources["trial"]
    device = resources["contract"]["device"]
    returned = placement["training_return"]
    require(target["run"] == order["order"]["run"] == prior["order"]["run"] == billing["run"]
            and target["boot"] == order["state_audit"]["machine"]["boot"]
            and same(target, resources["checkpoint_retention"]["subject"])
            and same(resources["contract"], order["order"]["contract"])
            and prior["reference"]["source"]["run"] == REMOTE
            and prior["reference"]["source"]["archive_sha256"] == REMOTE_PIN
            and prior["reference"]["status"] == "verified_isolated_cpu_replay"
            and prior["reference"]["release"] is False and resources["read_only"] is True
            and prior["order"]["decision"] == billing["decision"] == "hold"
            and prior["order"]["local_net_units"] == resources["training_review"]["net_units"]
            and closeout["status"] == "pending" and "device" in closeout["missing_receipts"]
            and "slot_trial" not in order, "unbound returned-slot handoff")

    final = order["planning"]["track"][-1]
    frame = placement["decisions"][final["name"]]
    local = locally_ready(order, returned, final["end"])
    # CPU and training are simultaneous requirements of one worker, never additive.
    spare = max(0, frame["free"] - placement["protected_cpu_slots"] - frame["returning"])
    available = min(spare, int(returned["free_delta"]["training"])) if local else 0
    gate, snapshot = trial["admission"], trial["snapshot"]
    require(spare == frame["spare"] and available == frame["reviewable_slots"]
            and snapshot["slots"] - snapshot["reserved"] == frame["reviewable_slots"]
            and trial["slot_deficit"] == max(0, trial["limits"]["slots"]-available)
            and gate["mode"] == "hold" and gate["slots"] == 0 and gate["auto_promote"] is False,
            "slot review disagrees with capacity or admission")
    missing = [k for k, present in trial["evidence"].items() if not present]
    if trial["slot_deficit"]:
        missing.append("spare_slots")
    return dict(run=target["run"], device=device, unverified_bindings=closeout["unverified_bindings"][device],
                customer_units=prior["order"]["local_net_units"], lease=returned["lease"],
                local_ready=local, recovery_span_ns=placement["recovery_span_ns"],
                protected_cpu_slots=placement["protected_cpu_slots"], reviewable_slots=available,
                pool_coverage_s=trial["pool_coverage_s"], required_history_s=trial["limits"]["stable_s"],
                required_slots=trial["limits"]["slots"], missing=missing, decision=gate["mode"],
                trial_slots=gate["slots"], missing_receipts=closeout["missing_receipts"])


def replay_claims(x, current_run):
    """Check the recorded requests against the gate in memory, without running any updates."""
    scope = x["scope"]
    now = x["worker"]["expires"] - TTL_NS
    require(x["start"] < now <= x["worker"]["at"], "unbound trial expiry")
    gate = Gate(scope, clock=lambda: now)
    # Counterfactual only: keep tenant, project, epoch and nonce, change just the order.
    foreign = gate.claim([*scope[:2], current_run, *scope[3:]], 0)
    require(foreign == "denied" and gate.next == 0, "foreign order consumed a trial slice")
    steps = []
    for record in sorted([*x["slices"], x["duplicate"]], key=lambda row: row["start"]):
        now = record["start"]
        state = gate.claim(scope, record["index"])
        require(state == record["state"] and len(record["steps"]) == (SLICE if state == "claimed" else 0),
                "trial claim disagrees with work")
        steps.extend(record["steps"])
    remaining = STEP_LIMIT - len(steps)
    now = x["withdraw"]
    gate.cancel(scope)
    now = x["late"]["start"]
    require(remaining >= SLICE and x["withdraw"] < now < gate.until and x["late"]["index"] == gate.next
            and gate.claim(scope, gate.next) == x["late"]["state"] == "denied" and not x["late"]["steps"],
            "missing in-budget withdrawal")
    return steps, remaining, foreign


def site_review(data, report, budget, current_run):
    x = data["slot_trial"]
    returned = training_return(data)
    require(locally_ready(data, returned, x["start"]) and x["returned"]["free"] == returned["free_after"]
            and x["held"]["free"] == returned["free_before"] and report["release"] is False,
            "changed service reservation or incomplete slot return")
    steps, remaining, foreign = replay_claims(x, current_run)
    events, history = statement(data["order"], x["after"], data["leases"], x["scope"][2])
    worker = x["worker"]["pid"]
    require(len(steps) == report["trial_steps"] and history[-1]["net_units"] == report["charged"]
            and same(x["before"], x["after"]) and all(r["line"]["owner"] != worker for r in events.values()),
            "trial work entered customer progress or billing")

    # Include setup and teardown, even when the customer's requests fall outside the updates.
    start, end = x["start"], x["returned"]["end"]
    first, last = x["slices"][0]["start"], x["slices"][-1]["end"]
    service = measure(data, start, end, budget_ns=budget)
    during = measure(data, first, last, budget_ns=budget)
    overlap = sum(any(a < r[5] and b > r[4] for a, b in steps) for r in data["api"] if first <= r[2] < last)
    require(during["calls"] == report["concurrent"]["calls"] and overlap > 0, "missing concurrent inference")
    return dict(boot=x["host"], customer_units=history[-1]["net_units"], customer_steps=len(x["after"]),
                trial_steps=len(steps), trial_cpu_ns=report["trial_cpu_ns"], unused_steps=remaining,
                cross_run_replay=foreign, duplicate=x["duplicate"]["state"], after_withdrawal=x["late"]["state"],
                remaining_ns_after_denial=x["worker"]["expires"]-x["late"]["end"],
                held_free=x["held"]["free"], returned_free=x["returned"]["free"],
                setup_ns=report["setup_ns"], update_span_ns=report["span_ns"],
                withdrawal_to_stop_ns=x["stop"]-x["withdraw"], stop_to_confirmation_ns=report["reclaim_ns"],
                withdrawal_to_confirmation_ns=end-x["withdraw"], total_window_ns=end-start,
                all_arrivals=service, update_arrivals=during, batches_overlapping_steps=overlap,
                alarm_late=report["alarm_late"], alarms_during_window=sum(
                    len(a[6]) for a in data["alarms"] if start <= a[2] < end))


def review(order, resources):
    current = allocation(order, resources)
    budget = resources["meter_takeover"]["order"]["ordinary_budget_ns"]
    reference = dict(source=dict(run=RUN+"-1", revision=REV, archive_sha256=PIN), release=False)
    try:
        archives = load()
        reports = replay(archives)
        sites = {site: site_review(archives["order-"+site], report, budget, current["run"])
                 for site, report in reports.items()}
        require(current["run"] != reference["source"]["run"]
                and len({tuple(d["slot_trial"]["scope"]) for d in archives.values()}) == len(sites)
                and all(s["boot"] != resources["source"]["boot"] for s in sites.values()),
                "current order reused as slot evidence")
        reference.update(status="verified_isolated_cpu_replay", ordinary_budget_ns=budget, sites=sites)
    except (FileNotFoundError, ValueError) as error:
        reference.update(status="unverified", reason="missing" if isinstance(error, FileNotFoundError) else str(error))
        action = "verify_returned_slot_archive"
    else:
        if any(s["all_arrivals"]["late"] or s["alarm_late"] for s in sites.values()):
            action = "review_service_continuity"
        else:
            action = "review_slot_reentry"
    return dict(order=current, reference=reference, next_action=action)
