"""Read-only resource decisions for an already verified GitHub CPU receipt."""
from dataclasses import asdict

from alarm_review import require
from campaign import Pool, Trial, admit
from order_planning import stable
from placement_handoff import review as review_candidate
from pool_review import LIMIT, RESOURCES
from tool_receipts import review as review_tools

# The pinned ascend-serving lab policy retains one logical CPU for failover.
# Online occupancy is already excluded from Ray's free vector.
PROTECTED_CPU_SLOTS = 1


def placement(site, order, report):
    points = order["planning"]["readings"]
    rows = order["planning"]["track"]
    decisions, candidates = {}, []
    for row in rows:
        free = int(row["free"][0])
        spare = max(0, free - PROTECTED_CPU_SLOTS - row["returning"])
        _, enabled, mode, _, frozen = row["policy"]
        confirmed = stable([p for p in points if p["at"] <= row["start"]], row["start"])
        if not enabled or mode != "auto" or frozen:
            action = "hold"
        elif not spare:
            action = "capacity"
        else:
            action = "candidate" if confirmed else "hold"
        # planning_review has independently checked the exact compiler output.
        plan = row["plans"]["deploy"]
        recorded = "candidate" if isinstance(plan, dict) else plan
        require(action == recorded and confirmed == row["steady"], "placement replay mismatch")
        decisions[row["name"]] = dict(free=free, returning=row["returning"], spare=spare, action=action)
        if action == "candidate":
            candidates.append(review_candidate(site, order, report, row["name"]))
    require(len(candidates) == report["placement_candidates"], "candidate count")
    return dict(logical_capacity=dict(zip(RESOURCES, order["capacity"])),
                protected_cpu_slots=PROTECTED_CPU_SLOTS, decisions=decisions,
                recovery_epochs=[p["epoch"][0] for p in points],
                recovery_span_ns=points[-1]["at"]-points[0]["at"],
                candidates=candidates, applied=report["applied"])


def workload(order, report):
    usage = report.get("inference")
    return dict(window_ns=order["window"][1]-order["window"][0], batches=len(order["api"]),
                torch=order["state_audit"]["machine"]["torch"],
                protected_requests=sum(len(a[6]) for a in order["alarms"]),
                alarm_budget_ms=LIMIT/1e6, alarm_max_ms=report["max_alarm_ms"],
                alarm_late=report["late"], inference=usage,
                command_late=usage["commands"]-usage["on_time_commands"] if usage else None,
                training_steps=report["billed_steps"], bill=report["synthetic_bill"],
                released_epochs=[epoch for _, epoch, status in order["leases"] if status == "released"],
                final_policy=report["final_policy"])


def pool_snapshot(site, order, load, schedule):
    last = order["planning"]["track"][-1]
    machine = order["state_audit"]["machine"]
    spare = schedule["decisions"][last["name"]]["spare"]
    slots = int(schedule["logical_capacity"]["CPU"])
    # One partial snapshot. Neither the two recovery frames nor the released
    # training leases certify pool health, isolation or an experiment grant.
    binding = site if site["mapping"] == "verified" else {}
    usage = load["inference"]
    online = (f'{usage["commands"]} commands@{usage["synthetic_deadline_ms"]}ms' if usage
              else f'{load["batches"]} batches')
    return Pool(at=last["start"]//10**9, pool=binding.get("pool"), chip=machine["cpu"],
                topology=binding.get("topology"), deployment=binding.get("deployment"),
                workload=f'{load["protected_requests"]} alarms@{load["alarm_budget_ms"]}ms/'
                         f'{online}/{load["training_steps"]} steps',
                slots=slots, reserved=slots-spare, link_gbps=binding.get("usable_link_gbps"),
                lease_until=None, healthy=None, authorized=None, isolated=None)


def trial_review(point, load, profile, *, history=()):
    limits = Trial()
    observations = (*history, point)
    gate = admit(observations, point.at, limits)
    usage = load["inference"]
    # Coverage is independent of permission and of the length of the order.
    # admit() separately checks stability, reservations and eligibility.
    covered = (point.pool and all(p.pool == point.pool for p in history)
               and all(0 < b.at-a.at <= limits.gap_s for a, b in zip(history, observations[1:])))
    span = point.at-observations[0].at if covered else 0
    checks = dict(
        site_binding=bool(point.pool and point.topology),
        pool_history=span >= limits.stable_s,
        pool_health=point.healthy is not None,
        usable_link_gbps=type(point.link_gbps) is int and point.link_gbps > 0,
        experiment_authorization=point.authorized is True,
        isolated_lease=point.isolated is True and point.lease_until is not None,
        command_metering=usage is not None,
        model_profile=bool(usage and point.deployment and isinstance(profile, dict)
                           and profile.get("model") == usage["model"]
                           and profile.get("deployment") == point.deployment
                           and {"flops_s", "memory_Bps", "flops", "memory_bytes", "link_bytes", "measured"}
                           <= profile.keys()),
    )
    return dict(limits=asdict(limits), snapshot=asdict(point), pool_coverage_s=span,
                slot_deficit=limits.slot_deficit(point), admission=gate, evidence=checks)


def assess(site, order, report, hashes):
    """Join only after the original receipt, site and order have passed audit."""
    schedule = placement(site, order, report)
    candidate, = schedule["candidates"]
    load = workload(order, report)
    point = pool_snapshot(site, order, load, schedule)
    trial = trial_review(point, load, order["state_audit"]["machine"].get("model_profile"))
    missing = [name for name, present in trial["evidence"].items() if not present]
    mode = "hold" if missing else trial["admission"]["mode"]
    contract = order["order"]["contract"]
    tools, pending = review_tools(order, report)
    # A held tool request stays with the operator. The billing reviewer can
    # independently follow the original charge even when a reversal was replayed.
    adjustments = sorted({r["line"]["reverses"] for r in order["order"]["meter"] if r["line"]["reverses"]})
    if load["command_late"] is None:
        action = "review_command_metering"
    elif load["command_late"] or load["alarm_late"]:
        action = "review_dispatch_delays"
    elif candidate["retained_service"] != "on_time":
        action = "review_service_continuity"
    elif adjustments:
        action = "review_training_adjustments"
    elif candidate["dependencies"]["deployment"] == "hold":
        action = "review_site_bindings"
    else:
        action = "review_trial_admission"
    source = dict(evidence=report["evidence"], run=report["run"], revision=report["revision"],
                  boot=site["boot"], sources=site["sources"], sha256=hashes)
    host = {key: site[key] for key in ("cpus", "available_ram", "root_type", "available_bytes",
                                      "available_inodes", "interfaces", "mapping", "write_allowed")}
    resources = dict(source=source, contract=contract, host=host, workload=load, placement=schedule,
                     trial=trial, tool_review=tools, pending_tool_intents=pending,
                     reversed_training_events=adjustments, next_action=action, read_only=True)
    return dict(resources=resources, engine_trial=mode, missing=missing)
