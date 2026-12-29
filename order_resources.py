"""Read-only resource decisions for an already verified GitHub CPU receipt."""
from dataclasses import asdict

from alarm_review import require
from campaign import Pool, Trial, admit, ceiling
from compute_charges import lease_basis, online_delivery
from fallback_dispatch import review as review_fallback
from inference_receipt import review_execution
from order_planning import confirmed_after_return
from order_work import LAYOUTS, control_work, transfer_screen
from placement_handoff import replacement_plan, review as review_candidate, training_return
from pool_review import LIMIT, RESOURCES
from site_probe import dispatch_boundary
from tenant_drill import JOB, reconcile_return
from tool_receipts import review as review_tools
from training_receipts import review as review_training, review_feedback
from training_service import review as review_training_service

# The pinned ascend-serving lab policy retains one logical CPU for failover.
# Online occupancy is already excluded from Ray's free vector.
PROTECTED_CPU_SLOTS = 1


def placement(site, order, report, admission):
    returned = training_return(order)
    require((admission["owner"], admission["epoch"], admission["trainer_active_ns"]) ==
            (returned["owner"], returned["epoch"], returned["active_observed_ns"]),
            "different returning trainer")
    points = order["planning"]["readings"]
    rows = order["planning"]["track"]
    decisions, candidates = {}, []
    for row in rows:
        free = int(row["free"][0])
        # Keep one slot through manual review. Once the actor is running,
        # Ray already excludes it from free capacity.
        returning = int(admission["telemetry_ready_ns"] <= row["start"] < admission["trainer_active_ns"])
        require(returning == row["returning"], "training reservation differs from recovery timeline")
        spare = max(0, free - PROTECTED_CPU_SLOTS - returning)
        _, enabled, mode, epoch, frozen = row["policy"]
        # Only post-return readings available to this decision can confirm reuse.
        confirmed = (epoch == returned["epoch"] and row["free"] == returned["free_after"]
                     and confirmed_after_return(points, row["start"], returned["released_plan_end_ns"], row["free"]))
        allowed = enabled and mode == "auto" and not frozen
        reviewable = spare if allowed and confirmed else 0
        if not allowed:
            action = "hold"
        elif not spare:
            action = "capacity"
        else:
            action = "candidate" if reviewable else "hold"
        # planning_review has independently checked the exact compiler output.
        plan = row["plans"]["deploy"]
        recorded = "candidate" if isinstance(plan, dict) else plan
        require(action == recorded and confirmed == row["steady"], "placement replay mismatch")
        decisions[row["name"]] = dict(free=free, returning=returning, spare=spare, action=action,
                                      reviewable_slots=reviewable)
        if order["inflight"]["intake"]["durable"] <= row["start"] < admission["trainer_active_ns"]:
            decisions[row["name"]]["training"] = replacement_plan(order, row, admission, allowed, PROTECTED_CPU_SLOTS)
        if action == "candidate":
            candidates.append(review_candidate(site, order, report, row["name"]))
    starts = [d["training"] for d in decisions.values() if d.get("training", {}).get("action") == "resume"]
    first = order["canary"][0]
    require(len(starts) == 1 and starts[0]["epoch"] == admission["epoch"]
            and starts[0]["next_step"] == first["step"] and starts[0]["source_sha256"] == first["source"]
            and first["owner"] == admission["owner"], "unconfirmed replacement or wrong checkpoint")
    require(len(candidates) == report["placement_candidates"], "candidate count")
    return dict(logical_capacity=dict(zip(RESOURCES, order["capacity"])),
                protected_cpu_slots=PROTECTED_CPU_SLOTS, decisions=decisions, training_return=returned,
                recovery_epochs=[p["epoch"][0] for p in points],
                recovery_observed_ns=[p["at"] for p in points],
                recovery_span_ns=points[-1]["at"]-points[0]["at"],
                candidates=candidates, applied=report["applied"])


def resource_closeout(order, training, schedule, site, order_sha256):
    """Reconcile the managed job separately from its synthetic per-step bill."""
    returned = schedule["training_return"]
    charge = training["charges"][-1]
    contract = order["order"]["contract"]
    require(contract == asdict(JOB) and training["run"] == order["order"]["run"]
            and (training["tenant"], training["project"]) == (JOB.tenant, JOB.number)
            and all(charge[k] == returned[k] for k in ("step", "owner", "epoch", "checkpoint_sha256")),
            "final charge and returned training slot differ")
    # Only job completion is evidenced here. Neither the Ray lease nor the
    # host root filesystem supplies a provider device, storage or cost receipt.
    candidate, = schedule["candidates"]
    compute = candidate["dependencies"]["compute"]
    storage = candidate["dependencies"]["storage"]
    require(candidate["run"] == training["run"] == site["run"]
            and site["boot"] == order["state_audit"]["machine"]["boot"]
            and compute["training_device"] == JOB.device and storage["training_volume"] == JOB.volume
            and compute["training_leases_released"] and returned["lease"] == "released",
            "unrelated device, volume or outstanding lease")
    target = dict(order=contract, run=training["run"], boot=site["boot"], order_sha256=order_sha256,
                  event=charge["event"], **{k: returned[k] for k in (
                      "step", "owner", "epoch", "checkpoint_sha256", "lease", "commit_ack_ns",
                      "exit_and_free_observed_ns", "released_plan_start_ns")})
    result = reconcile_return(target, lease_basis(order, training, target))
    return dict(job="finished", final_event=charge["event"],
                unverified_bindings={JOB.device: compute["unverified"], JOB.volume: storage["unverified"]},
                **result)


def workload(order, report, training, fallback):
    usage = report.get("inference")
    return dict(window_ns=order["window"][1]-order["window"][0], batches=len(order["api"]),
                torch=order["state_audit"]["machine"]["torch"],
                protected_requests=sum(len(a[6]) for a in order["alarms"]),
                alarm_budget_ms=LIMIT/1e6, alarm_max_ms=report["max_alarm_ms"],
                alarm_late=report["late"], inference=usage,
                primary_exceptions={phase: batch["primary"] for phase, batch in fallback["batches"].items()},
                command_late=usage["commands"]-usage["on_time_commands"] if usage else None,
                training_steps=training["net_units"], bill=training["status"],
                released_epochs=[epoch for _, epoch, status in order["leases"] if status == "released"],
                final_policy=report["final_policy"])


def pool_snapshot(site, order, load, schedule, boundary=None):
    last = order["planning"]["track"][-1]
    machine = order["state_audit"]["machine"]
    spare = schedule["decisions"][last["name"]]["reviewable_slots"]
    slots = int(schedule["logical_capacity"]["CPU"])
    if boundary is not None:
        slots = boundary["cpu_ceiling_milli"] // 1000
        spare = min(spare, boundary["spare_cpu_slots"])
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


def throughput(point, usage, profile, *, control=None):
    """Only a measured, consistently scoped profile may supply the hardware roof."""
    # The pool workload string alone omits batch shape and the receiving endpoint.
    demand = ("model", "scope", "batches", "commands", "input_tokens", "output_tokens", "synthetic_deadline_ms")
    expected = dict(deployment=point.deployment, workload=point.workload, unit="output_token")
    if usage:
        expected.update({k: usage[k] for k in demand})
    if control is not None:
        # The CPU receipt identifies a decoder and runtime, but does not attest arithmetic
        # precision. A self-declared dtype in model_profile cannot supply that missing evidence.
        target = control["target"]
        expected.update(run=control["run"], revision=control["revision"], boot=target["boot"],
                        chip=point.chip, topology=point.topology, pool=point.pool,
                        engine=control["path"], torch=target["torch"], batch=target["batch"],
                        decoder_sha256=control["decoder_sha256"], endpoint=target["endpoint"],
                        precision=control["precision"])
    unverified = [k for k, v in expected.items() if v is None or v == ""]
    mismatches = []
    if isinstance(profile, dict):
        mismatches = [k for k, v in expected.items() if v is not None and profile.get(k) != v]
    bound = bool(usage and isinstance(profile, dict) and not unverified and not mismatches)
    fields = ("flops_s", "memory_Bps", "flops", "memory_bytes", "link_bytes", "measured")
    inputs = {k: profile.get(k) if bound else None for k in fields}
    inputs["link_gbps"] = point.link_gbps
    missing = [k for k, v in inputs.items() if v is None]
    result = dict(profile_bound=bound, unit="output_token", missing_inputs=missing, ceiling=None)
    if control is not None:
        result.update(unverified_identity=unverified, profile_mismatches=mismatches)
    if control is not None and profile is not None and not bound:
        return dict(result, status="unbound")
    if missing:
        return dict(result, status="incomplete")
    try:
        result["ceiling"] = ceiling(**inputs)
    except ValueError:
        return dict(result, status="inconsistent")
    return dict(result, status="computed", inputs=inputs)


def trial_review(point, load, profile, *, history=(), control=None):
    limits = Trial()
    observations = (*history, point)
    gate = admit(observations, point.at, limits)
    usage = load["inference"]
    hardware = throughput(point, usage, profile, control=control)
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
        model_profile=hardware["ceiling"] is not None,
    )
    return dict(limits=asdict(limits), snapshot=asdict(point), pool_coverage_s=span,
                slot_deficit=limits.slot_deficit(point), admission=gate, evidence=checks, hardware=hardware)


def review_site(site, admission_sha256, order, schedule):
    """Reconstruct the decision using the raw admission and the audited return, never routing totals."""
    plan, = schedule["candidates"]
    frame = schedule["decisions"][plan["at"]]
    require(type(order.get("container_limits")) is dict and type(order.get("routing")) is dict,
            "missing live container observation or dispatch")
    limits = dict(order["container_limits"])
    observed = limits.pop("at")
    require(type(observed) is int and plan["decided_ns"] < observed < order["routing"]["decision"]["issued_ns"],
            "container limits outside decision")
    slots = int(schedule["logical_capacity"]["CPU"])
    boundary = dispatch_boundary(site, admission_sha256, limits, slots, frame["free"],
                                 schedule["protected_cpu_slots"], frame["returning"])
    dependencies = plan["dependencies"]
    blockers = boundary["blocked_by"]
    require(None not in limits.values() and limits["quota_us"] <= 2 * limits["period_us"]
            and limits["memory_bytes"] <= 6144 * 1024**2, "unconfirmed container limits")
    whole = min(slots, site["cpus"], limits["affinity_cpus"], limits["quota_us"] // limits["period_us"])
    spare = max(0, frame["reviewable_slots"] - (slots - whole))
    require(boundary["spare_cpu_slots"] == spare and ("cpu_headroom" in blockers["deploy"]) == (spare == 0)
            and set(dependencies["blockers"]) <= set(blockers["deploy"])
            and dependencies["network"]["unverified"] == blockers["change_route"]
            and dependencies["storage"]["unverified"] == blockers["move_volume"]
            and boundary["resource_eligible"] == boundary["allowed_actions"] == ["retain_existing_service"],
            "unsafe site dispatch")
    return boundary


def dispatch_decision(order, resources, boundary):
    """Rebuild the live instruction from the audited lease, plan and reservations."""
    placement = resources["placement"]
    plan, = placement["candidates"]
    frame = placement["decisions"][plan["at"]]
    returned = placement["training_return"]
    gate = resources["trial"]["admission"]
    require(gate["mode"] == "hold" and gate["slots"] == 0
            and plan["dependencies"]["deployment"] == "hold" and not plan["auto_apply"],
            "unexpected lab authority")
    binding = dict(actor=resources["training_service"]["actor"], epoch=plan["epoch"], frame=plan["at"],
                   protected_cpu_slots=placement["protected_cpu_slots"], free=frame["free"],
                   returning=frame["returning"], reviewable_slots=frame["reviewable_slots"],
                   additional_slots=0, deployment=plan["dependencies"]["deployment"], plan_sha256=plan["plan_sha256"])
    expected = dict(scope=order["dispatch"]["scope"], revision=resources["source"]["revision"],
                    site=boundary, observed_ns=order["container_limits"]["at"],
                    action="retain_existing_service", planned_ns=plan["decided_ns"],
                    returned={k: returned[k] for k in ("step", "owner", "epoch", "lease",
                                                       "checkpoint_sha256", "exit_and_free_observed_ns")}, **binding)
    execution = review_execution(order, expected)
    execution["site"] = boundary
    status = "on_time" if execution["commands"] == execution["on_time"] else "late"
    return dict(next_action=resources["next_action"], service=execution["action"], execution=execution,
                retained_service=status, commands=execution["commands"], on_time=execution["on_time"],
                trial_slots=gate["slots"], applied=placement["applied"], **binding)


# Labels describe the cited public scope, never an engine installed on the order's host.
ENGINE_EVIDENCE = {
    "DeepSeek-R1-0528-W8A8": {
        "vLLM Ascend": ("0.21.0rc_A3_nightly_list", "verify_successful_0528_build"),
        "SGLang Ascend": ("sgl-npu_A2_A3_support_table", "verify_quantized_checkpoint_identity"),
    },
    "MiniCPM-o-4_5": {
        "vLLM Ascend": ("generic_vllm_text_output_only", "verify_ascend_image_to_text"),
        "SGLang Ascend": ("generic_author_claim_ascend_table_2_6", "verify_ascend_4_5_support"),
    },
}


def capacity_review(resources, boundary):
    """Select evidence to review. No order traffic, leases or performance are assigned to these cells."""
    work = resources["work_bounds"]
    margin = work["min_delivery_margin_ns"]
    trial = resources["trial"]
    hardware = trial["hardware"]
    action = resources["next_action"]
    defer = None
    if action != "retain_existing_service":
        defer = action
    elif margin <= 0 or work["required_flop_per_s_if_outside_unchanged"] is None:
        defer = "review_deadline_headroom"
    elif hardware["status"] in ("inconsistent", "unbound"):
        defer = "review_profile_attribution"

    scenarios, cells, checks = {}, [], {}
    for model, engines in ENGINE_EVIDENCE.items():
        screen = transfer_screen(LAYOUTS[model], margin)
        scenarios[model] = screen
        # An ideal link can rule out an extra serial copy. It can never authorize a move.
        fits = screen["added_to_slowest_request"]["link_floor_fits"]
        placement = "verify_transfer_path" if fits else "review_local_kv_residency"
        if not defer:
            checks[model] = placement
        for engine, (evidence, prerequisite) in engines.items():
            cells.append(dict(model=model, engine=engine, public_evidence=evidence,
                              project_measurement="unverified", comparable=False,
                              review_actions=[] if defer else [prerequisite, placement]))

    first = defer or ("verify_transfer_path" if "verify_transfer_path" in checks.values()
                      else "review_local_kv_residency")
    summary = dict(run=work["run"], order_sha256=resources["source"]["sha256"]["order"],
                   service_action=action, review_first=first,
                   placement_checks=checks, control_model=work["model"], control_path=work["path"],
                   required_flop_per_s=work["dense_estimate"]["required_flop_per_s"],
                   required_flop_per_s_if_outside_unchanged=work["required_flop_per_s_if_outside_unchanged"],
                   actor_budget_ns=work["tightest_observed"]["actor_budget_ns"],
                   min_delivery_margin_ns=margin, hardware_status=hardware["status"],
                   spare_cpu_slots=boundary["spare_cpu_slots"], comparable_cells=sum(c["comparable"] for c in cells),
                   read_only=True, migration_allowed=False, trial_slots=trial["admission"]["slots"])
    return dict(summary=summary, references_as_of="2026-12-29", cells=cells, conditional_kv=scenarios,
                excluded_benchmarks={"vllm_ascend_0.13.0_128k_pd": "R1_revision_0528_unconfirmed",
                                     "OpenBMB_4_5_BF16": "no_matching_ascend_configuration"},
                missing_for_comparison=["weights_sha256", "quantization_recipe", "tokenizer", "template",
                                        "kv_dtype_and_layout", "engine_build", "license", "device_and_topology",
                                        "traffic_mix_and_cache", "quality_and_client_slo", "same_scope_benchmark"],
                stages={"prefill": "request", "decode": "output_token", "training": "effective_step"},
                missing_per_stage=["precision", "flops_s", "flops_per_unit", "memory_Bps", "memory_bytes_per_unit",
                                   "usable_link_gbps", "critical_link_bytes_per_unit", "qualified_units_per_s"])


def assess(site, order, report, hashes, evidence, *, include_history=False, closeout_evidence=None):
    """Join audited inputs. Only frozen receipt replay may consult other drills."""
    require(include_history or closeout_evidence is None, "supplemental evidence requires archive review")
    fallback = review_fallback(order, report, evidence)
    schedule = placement(site, order, report, fallback["training"])
    candidate, = schedule["candidates"]
    training = review_training(order, report)
    service = review_training_service(order, report, training, fallback["training"])
    closeout = resource_closeout(order, training, schedule, site, hashes["order"])
    load = workload(order, report, training, fallback)
    boundary = None if include_history else review_site(site, hashes["admission"], order, schedule)
    point = pool_snapshot(site, order, load, schedule, boundary)
    control = None if include_history else control_work(order, report)
    trial = trial_review(point, load, order["state_audit"]["machine"].get("model_profile"), control=control)
    missing = [name for name, present in trial["evidence"].items() if not present]
    mode = "hold" if missing else trial["admission"]["mode"]
    contract = order["order"]["contract"]
    tools, pending = review_tools(order, report)
    # A reconciled reversal remains evidence, not an outstanding action.
    adjustments = [training["adjustment"]["original_event"]]
    if load["command_late"] is None:
        action = "review_command_metering"
    elif load["command_late"] or load["alarm_late"]:
        action = "review_dispatch_delays"
    elif not include_history and report["metering"]["storage"]["status"] != "received":
        action = "hold_usage_settlement"
    elif candidate["retained_service"] != "on_time" or service["status"] != "on_time":
        action = "review_service_continuity"
    else:
        action = "retain_existing_service"
    source = dict(evidence=report["evidence"], run=report["run"], revision=report["revision"],
                  boot=site["boot"], sources=site["sources"], sha256=hashes)
    host = {key: site[key] for key in ("cpus", "available_ram", "root_type", "available_bytes",
                                      "available_inodes", "block_inventory", "interfaces", "mapping", "write_allowed")}
    resources = dict(source=source, contract=contract, host=host, workload=load, placement=schedule,
                     trial=trial, tool_review=tools, pending_tool_intents=pending,
                     training_review=training, reversed_training_events=adjustments, resource_closeout=closeout,
                     fallback_dispatch=fallback, training_service=service,
                     next_action=action, read_only=True)
    result = dict(resources=resources, engine_trial=mode, missing=missing)
    if not include_history:
        result["dispatch"] = dispatch_decision(order, resources, boundary)
        resources["work_bounds"] = control
        resources["engine_review"] = capacity_review(resources, boundary)
        result["dispatch"]["capacity_review"] = resources["engine_review"]["summary"]
        result["training_feedback"] = review_feedback(order, report, training, site)
        # The two inputs carry neither provider receipts nor a customer ledger.
        result["business_closeout"] = dict(decision="hold", provider=closeout["status"],
                                           usage_delivery=report["metering"]["storage"]["status"],
                                           recipient="unverified", external_invoice="unverified",
                                           resend_allowed=False, pending_tools=[t["request"] for t in pending])
        result["archive_only"] = dict(engine_comparison="unverified", independent_cutover="unverified",
                                      checkpoint_migration="unverified", remote_metering="unverified")
        return result

    comparison = None
    bounds = None
    cutover = None
    if action == "retain_existing_service" and "model_profile" in missing:
        from order_engine import review as review_engines
        comparison = review_engines(order, report, point.deployment)
        action = comparison["next_action"]
        if action == "review_order_work_bounds":
            from order_work import review as review_work
            bounds = review_work(order, report, comparison["order"])
            comparison["handoff"] = comparison.pop("next_action")
            if bounds["min_delivery_margin_ns"] > 0:
                from cutover_review import review as review_cutover
                cutover = review_cutover(site, order, report, evidence, candidate, bounds)
                action = cutover["next_action"]
            else:
                action = "review_dispatch_delays"
    elif action == "retain_existing_service":
        if closeout["status"] != "matched" or candidate["dependencies"]["deployment"] == "hold":
            action = "await_site_receipts"
        else:
            action = "review_trial_admission"
    endpoint = None
    if action == "review_existing_endpoint":
        from endpoint_handoff import review as review_endpoint
        endpoint = review_endpoint(order, report, evidence, candidate, cutover)
        cutover["handoff"] = cutover.pop("next_action")
        action = endpoint["next_action"]
    settlement = None
    if action == "review_endpoint_settlement":
        from endpoint_settlement import review as review_settlement
        settlement = review_settlement(site, report, endpoint, cutover, training)
        endpoint["handoff"] = endpoint.pop("next_action")
        if settlement["gateway"]["status"] != "verified_behavior_only":
            action = "verify_settlement_archive"
        elif settlement["reversal"]["status"] != "verified_simulation_only":
            action = "verify_reversal_archive"
        elif "storage" in closeout["missing_receipts"]:
            action = "review_checkpoint_retention"
        else:
            action = "await_site_receipts"
    resources["next_action"] = action
    if comparison is not None:
        resources["engine_comparison"] = comparison
    if bounds is not None:
        resources["work_bounds"] = bounds
    if cutover is not None:
        resources["cutover"] = cutover
    if endpoint is not None:
        resources["existing_endpoint"] = endpoint
    if settlement is not None:
        resources["endpoint_settlement"] = settlement
    # Local readback belongs to closeout even when the gateway or an SLA needs attention first.
    if "storage" in closeout["missing_receipts"]:
        from checkpoint_retention import review as review_retention
        closeout["handoff"] = "review_checkpoint_retention"
        resources["checkpoint_retention"] = review_retention(order, resources)
    if action == "review_checkpoint_retention":
        from checkpoint_retention import review_delivery
        retention = resources["checkpoint_retention"]
        retention["delivery_reference"], archive = review_delivery(retention)
        if retention["delivery_reference"]["status"] != "verified_behavior_only":
            resources["next_action"] = "verify_checkpoint_archive"
        elif "mount_binding" in retention["contract_storage"]["missing"]:
            from checkpoint_routes import review as review_routes
            retention["handoff"] = "review_checkpoint_routes"
            routes = review_routes(resources, archive)
            resources["checkpoint_routes"] = routes
            resources["next_action"] = routes["next_action"]
        else:
            resources["next_action"] = "await_site_receipts"
    if resources["next_action"] == "review_checkpoint_retry_budget":
        from checkpoint_retry import review as review_retry
        routes = resources["checkpoint_routes"]
        retry = review_retry(resources)
        routes["handoff"] = routes.pop("next_action")
        resources["checkpoint_retry_budget"] = retry
        resources["next_action"] = retry["next_action"]
    if resources["next_action"] == "review_checkpoint_budget_recovery":
        from checkpoint_recovery import review as review_recovery
        retry = resources["checkpoint_retry_budget"]
        recovery = review_recovery(resources)
        retry["handoff"] = retry.pop("next_action")
        resources["checkpoint_budget_recovery"] = recovery
        resources["next_action"] = recovery["next_action"]
    if resources["next_action"] == "review_checkpoint_replacement":
        from checkpoint_replacement import review as review_replacement
        recovery = resources["checkpoint_budget_recovery"]
        replacement = review_replacement(resources)
        recovery["handoff"] = recovery.pop("next_action")
        resources["checkpoint_replacement"] = replacement
        resources["next_action"] = replacement["next_action"]
    if resources["next_action"] == "review_checkpoint_candidate_exhaustion":
        from checkpoint_exhaustion import review as review_exhaustion
        replacement = resources["checkpoint_replacement"]
        exhaustion = review_exhaustion(resources)
        replacement["handoff"] = replacement.pop("next_action")
        resources["checkpoint_candidate_exhaustion"] = exhaustion
        resources["next_action"] = exhaustion["next_action"]
    if resources["next_action"] == "review_checkpoint_object_version":
        from checkpoint_version import review as review_version
        exhaustion = resources["checkpoint_candidate_exhaustion"]
        version = review_version(resources)
        exhaustion["handoff"] = exhaustion.pop("next_action")
        resources["checkpoint_object_version"] = version
        resources["next_action"] = version["next_action"]
    if resources["next_action"] == "review_training_relay":
        from training_relay import review as review_relay
        version = resources["checkpoint_object_version"]
        relay = review_relay(order, resources)
        version["handoff"] = version.pop("next_action")
        resources["training_relay"] = relay
        resources["next_action"] = relay["next_action"]
    if resources["next_action"] == "review_shared_pool_standby":
        from shared_pool_standby import review as review_standby
        relay = resources["training_relay"]
        standby = review_standby(order, resources)
        relay["handoff"] = relay.pop("next_action")
        resources["shared_pool_standby"] = standby
        resources["next_action"] = standby["next_action"]
    if resources["next_action"] == "review_takeover_dispatch":
        from takeover_dispatch import review as review_dispatch
        standby = resources["shared_pool_standby"]
        dispatch = review_dispatch(order, resources, evidence)
        standby["handoff"] = standby.pop("next_action")
        resources["takeover_dispatch"] = dispatch
        resources["next_action"] = dispatch["next_action"]
    if resources["next_action"] == "review_receipt_contention":
        from receipt_contention import review as review_contention
        dispatch = resources["takeover_dispatch"]
        contention = review_contention(order, resources, report)
        dispatch["handoff"] = dispatch.pop("next_action")
        resources["receipt_contention"] = contention
        resources["next_action"] = contention["next_action"]
    if resources["next_action"] == "review_same_file_metering":
        from same_file_metering import review as review_metering
        contention = resources["receipt_contention"]
        metering = review_metering(order, resources)
        contention["handoff"] = contention.pop("next_action")
        resources["same_file_metering"] = metering
        resources["next_action"] = metering["next_action"]
    if resources["next_action"] == "review_meter_takeover":
        from order_meter_takeover import review as review_meter_takeover
        metering = resources["same_file_metering"]
        takeover = review_meter_takeover(order, resources)
        metering["handoff"] = metering.pop("next_action")
        resources["meter_takeover"] = takeover
        resources["next_action"] = takeover["next_action"]
    if resources["next_action"] == "review_meter_rewind":
        from order_meter_rewind import review as review_rewind
        takeover = resources["meter_takeover"]
        rewind = review_rewind(order, resources)
        takeover["handoff"] = takeover.pop("next_action")
        resources["meter_rewind"] = rewind
        resources["next_action"] = rewind["next_action"]
    if resources["next_action"] == "review_closed_order":
        from order_closed import review as review_closed
        rewind = resources["meter_rewind"]
        closed = review_closed(order, resources)
        rewind["handoff"] = rewind.pop("next_action")
        resources["closed_order"] = closed
        resources["next_action"] = closed["next_action"]
    if resources["next_action"] == "review_receipt_restart":
        from order_receipt_restart import review as review_restart
        closed = resources["closed_order"]
        restart = review_restart(order, resources)
        closed["handoff"] = closed.pop("next_action")
        resources["receipt_restart"] = restart
        resources["next_action"] = restart["next_action"]
    if resources["next_action"] == "review_remote_post":
        from order_remote_post import review as review_remote_post
        restart = resources["receipt_restart"]
        remote, billing = review_remote_post(order, resources)
        restart["handoff"] = restart.pop("next_action")
        closeout["billing_review"] = billing
        resources["remote_post"] = remote
        resources["next_action"] = remote["next_action"]
    if resources["next_action"] == "review_returned_slot":
        from order_returned_slot import review as review_returned_slot
        remote = resources["remote_post"]
        returned = review_returned_slot(order, resources)
        remote["handoff"] = remote.pop("next_action")
        frame = schedule["decisions"][order["planning"]["track"][-1]["name"]]
        frame["trial_slots"] = returned["order"]["trial_slots"]
        frame["unassigned_slots"] = frame["reviewable_slots"] - frame["trial_slots"]
        resources["returned_slot"] = returned
        resources["next_action"] = returned["next_action"]
    if resources["next_action"] == "review_slot_reentry":
        from order_slot_reentry import review as review_reentry
        reentry = review_reentry(order, resources)
        returned = resources["returned_slot"]
        returned["handoff"] = returned.pop("next_action")
        resources["slot_reentry"] = reentry
        resources["next_action"] = reentry["next_action"]
    if resources["next_action"] == "review_slot_reclaim":
        from order_slot_reclaim import review as review_reclaim
        reclaim = review_reclaim(order, resources)
        reentry = resources["slot_reentry"]
        reentry["handoff"] = reentry.pop("next_action")
        resources["slot_reclaim"] = reclaim
        resources["next_action"] = reclaim["next_action"]
    if resources["next_action"] == "review_checkpoint_publication":
        from checkpoint_publication import review as review_publication
        publication, storage = review_publication(order, resources)
        reclaim = resources["slot_reclaim"]
        reclaim["handoff"] = reclaim.pop("next_action")
        closeout["storage_review"] = storage
        resources["checkpoint_publication"] = publication
        resources["next_action"] = publication["next_action"]
    if resources["next_action"] == "review_publication_restart":
        from publication_restart import review as review_controller
        controller, queries = review_controller(order, resources)
        publication = resources["checkpoint_publication"]
        publication["handoff"] = publication.pop("next_action")
        closeout["billing_review"]["publication_queries"] = queries
        resources["publication_restart"] = controller
        resources["next_action"] = controller["next_action"]
    if resources["next_action"] == "review_meter_volume":
        from order_meter_volume import review as review_volume
        volume, lookup = review_volume(order, resources)
        controller = resources["publication_restart"]
        controller["handoff"] = controller.pop("next_action")
        closeout["billing_review"]["volume_lookup"] = lookup
        resources["meter_volume"] = volume
        resources["next_action"] = volume["next_action"]
    if resources["next_action"] == "review_meter_fork":
        from order_meter_fork import review as review_fork
        fork, query = review_fork(order, resources)
        volume = resources["meter_volume"]
        volume["handoff"] = volume.pop("next_action")
        closeout["billing_review"]["replica_review"] = query
        resources["meter_fork"] = fork
        resources["next_action"] = fork["next_action"]
    if resources["next_action"] == "review_meter_path":
        from order_meter_path import review as review_meter_path
        path, request = review_meter_path(order, resources)
        fork = resources["meter_fork"]
        fork["handoff"] = fork.pop("next_action")
        closeout["billing_review"]["read_request"] = request
        resources["meter_path"] = path
        resources["next_action"] = path["next_action"]
    if resources["next_action"] == "review_meter_delivery":
        from order_meter_delivery import review as review_meter_delivery
        delivery, lookup = review_meter_delivery(order, resources)
        path = resources["meter_path"]
        path["handoff"] = path.pop("next_action")
        closeout["billing_review"]["delivery_lookup"] = lookup
        resources["meter_delivery"] = delivery
        resources["next_action"] = delivery["next_action"]
    if resources["next_action"] == "review_meter_file_identity":
        from order_meter_identity import review as review_meter_identity
        identity, query = review_meter_identity(order, resources)
        delivery = resources["meter_delivery"]
        delivery["handoff"] = delivery.pop("next_action")
        closeout["billing_review"]["application_lookup"] = query
        resources["meter_file_identity"] = identity
        resources["next_action"] = identity["next_action"]
    if resources["next_action"] == "review_recipient_authority":
        from order_recipient import review as review_recipient
        recipient, lookup, duty = review_recipient(order, resources)
        identity = resources["meter_file_identity"]
        identity["handoff"] = identity.pop("next_action")
        resources["tool_review"]["recipient_lookup"] = lookup
        resources["tool_review"]["duty_handoff"] = duty
        resources["recipient_authority"] = recipient
        resources["next_action"] = recipient["next_action"]
    if resources["next_action"] == "review_device_release":
        recipient = resources["recipient_authority"]
        recipient["handoff"] = recipient.pop("next_action")
        device = closeout["device_review"]
        if device["conflicts"]:
            resources["next_action"] = "resolve_device_dispute"
        else:
            device["handoff"] = "review_network_charges"
            resources["next_action"] = device["handoff"]
    if resources["next_action"] == "review_network_charges":
        from order_meter_path import network_handoff
        network = closeout["network_review"]
        network.update(network_handoff(resources))
        if network["conflicts"]:
            resources["next_action"] = "resolve_network_dispute"
        else:
            network["handoff"] = "review_volume_charges"
            resources["next_action"] = network["handoff"]
    if resources["next_action"] == "review_volume_charges":
        from checkpoint_publication import volume_handoff
        volume = closeout["volume_review"]
        volume.update(volume_handoff(resources))
        if volume["conflicts"]:
            resources["next_action"] = "resolve_volume_dispute"
        else:
            volume["handoff"] = "review_compute_charges"
            resources["next_action"] = volume["handoff"]
    if resources["next_action"] == "review_compute_charges":
        compute = closeout["compute_review"]
        compute["online_delivery"] = online_delivery(order, resources)
        if compute["conflicts"]:
            resources["next_action"] = "resolve_compute_dispute"
        elif compute["compute_due"]:
            resources["next_action"] = "review_compute_balance"
        else:
            from order_closeout import review as review_closeout
            compute["handoff"] = "review_closeout_consistency"
            closeout["consistency"] = review_closeout(order, resources, closeout_evidence)
            resources["next_action"] = closeout["consistency"]["next_action"]
    return result
