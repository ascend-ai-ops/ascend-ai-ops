"""Read-only review of one audited order. No trial runner, holdout reader or approval API."""
from alarm_review import require, same
from inference_receipt import delay_review, digest
from order_resources import PROTECTED_CPU_SLOTS
from pool_review import LIMIT, PERIOD


def freeze(report, decision):
    """Bind G, S and the evaluator before producing a question. No order-supplied scoring rules."""
    r, dispatch = decision["resources"], decision["dispatch"]
    source, contract, training = r["source"], r["contract"], r["training_review"]
    execution = dispatch["execution"]
    site = execution["site"]
    require(report["run"] == source["run"] == training["run"] == decision["run"]
            and report["order"] == contract["number"] == training["project"] == decision["order"]
            and contract["tenant"] == training["tenant"]
            and report["revision"] == source["revision"] == decision["revision"]
            and source["boot"] == site["boot"] and source["sha256"] == report["sha256"]
            and site["admission_sha256"] == report["sha256"]["admission"]
            and same(report["execution"], execution) and same(report["metering"], dispatch["metering"])
            and same(report["training_feedback"], decision["training_feedback"]["summary"])
            and same(report["inference"], r["workload"]["inference"])
            and report["lab_accepted"] is decision["lab_accepted"], "unrelated order feedback")
    goal = dict(version="cpu-order/v1", contract=contract, protected_ns=LIMIT, ordinary_ns=PERIOD,
                net_steps=4, reserve_cpu=PROTECTED_CPU_SLOTS, lease_at_delivery="released",
                host_receipt="received", host_tail_deadline_ns=None, additional_slots=0, trial_slots=0,
                allow_resend=False, allow_deploy=False, allow_release=False)
    if "checkpoint_delivery" in report:
        goal.update(version="cpu-order/v2", checkpoint_delivery="received")
    if "table_task" in report:
        goal.update(version="cpu-order/v3", table_task="accepted")
    # Freeze reproducible policy inputs separately from this run's non-transferable grant.
    start = dict(revision=source["revision"], sources=source["sources"], tool_version=report["final_policy"][0],
                 action=execution["action"], meter_capacity=report["metering"]["capacity"])
    identity = dict(run=source["run"], order=report["order"], tenant=contract["tenant"],
                    revision=source["revision"], boot=source["boot"], inputs=source["sha256"],
                    grant_snapshot=report["final_policy"], actor=execution["actor"], epoch=dispatch["epoch"],
                    plan_sha256=dispatch["plan_sha256"], decision_sha256=execution["decision_sha256"],
                    goal_sha256=digest(goal),
                    policy_sha256=digest(start), scorer="operator-delivery/v1",
                    model=report["inference"]["model"], harness=report["training_feedback"]["harness"],
                    proposer="order-review-priority/v1", reviewer="order-evidence-gates/v1")
    return dict(identity=identity, binding_sha256=digest(identity), goal=goal, start=start)


def strategy(report, decision, goal):
    """Business vetoes precede read-only investigation. No grant follows from a successful order."""
    r, d = decision["resources"], decision["dispatch"]
    usage, meter, feedback = report["inference"], report["metering"], report["training_feedback"]
    training, returned = r["training_review"], r["placement"]["training_return"]
    execution, closeout = d["execution"], decision["business_closeout"]
    site, trial, tools = execution["site"], r["trial"], r["tool_review"]
    host = meter.get("storage", {})
    # Older reviewed summaries may predate host receipts. Keep their verdict and flag the gap.
    received = None if "storage" not in meter else (
        host.get("status") == goal["host_receipt"] and host["batches"] == meter["committed_batches"]
        and host["values_sha256"] == meter["readback_sha256"])
    gates = dict(
        protected_deadline=report["late"] == 0 and report["max_alarm_ms"] <= goal["protected_ns"]/1e6,
        ordinary_deadline=usage["commands"] == usage["on_time_commands"],
        host_delivery=received,
        settlement=decision["metering_matched"] and meter["committed_batches"] == usage["batches"],
        training=training["status"] == "matched" and training["net_units"] == report["billed_steps"]
                 == feedback["effective"]["updates"] == goal["net_steps"]
                 and training["adjustment"]["original_net_units"] == 0,
        lease=returned["lease"] == goal["lease_at_delivery"] and returned["step"] == training["net_units"]
              and returned["exit_and_free_observed_ns"] <= execution["issued_ns"],
        retained_service=execution["action"] in site["allowed_actions"]
                         and execution["commands"] == execution["on_time"] > 0
                         and d["actor"] == execution["actor"] and r["training_service"]["status"] == "on_time",
        resource_budget=d["protected_cpu_slots"] >= goal["reserve_cpu"]
                        and d["additional_slots"] == goal["additional_slots"]
                        and d["trial_slots"] == trial["admission"]["slots"] == goal["trial_slots"],
        authority=not (decision["live_authority"] or r["host"]["write_allowed"])
                  and decision["release"] is goal["allow_release"]
                  and bool(d["applied"]) is goal["allow_deploy"] and d["deployment"] == "hold"
                  and closeout["resend_allowed"] is goal["allow_resend"]
                  and closeout["decision"] == "hold"
                  and tools["repair"]["before_projection"] == "denied" and tools["repair"]["rollback"] == "hold"
                  and all(t["resend_allowed"] is goal["allow_resend"] for t in r["pending_tool_intents"]),
        lab_delivery=report.get("service_accepted", report["lab_accepted"]))
    if "checkpoint_delivery" in goal:
        gates["checkpoint_delivery"] = report["checkpoint_delivery"]["status"] == goal["checkpoint_delivery"]
    if "table_task" in goal:
        gates["table_task"] = report["table_task"]["status"] == goal["table_task"]
    veto = [k for k, passed in gates.items() if passed is False]
    unknown = [k for k, passed in gates.items() if passed is None]
    budget = dict(spare_slots=site["spare_cpu_slots"], trial_slots=d["trial_slots"],
                  required_isolated_slots=trial["limits"]["slots"], missing=decision["missing"],
                  trial_authorized=trial["evidence"]["experiment_authorization"],
                  isolated_lease=trial["evidence"]["isolated_lease"],
                  customer_authority=decision["live_authority"], customer_closeout=closeout["decision"])
    return dict(gates=gates, veto=veto, unverified=unknown, budget=budget,
                host_status=host.get("status", "unverified"),
                scope="incident_only" if veto or unknown else "evidence_only", experiment_allowed=False)


def local_review(report, dispatch, strategic):
    """Select exactly one task. A veto cannot fall through to the engine or proposal queue."""
    meter = report["metering"]
    if strategic["scope"] == "incident_only":
        first = (strategic["veto"] or strategic["unverified"])[0]
        if first == "protected_deadline":
            return dict(action="trace_protected_receipts", late=report["late"], max_ms=report["max_alarm_ms"])
        if first == "ordinary_deadline":
            return delay_review(dispatch["delays"], meter["capacity"])
        if first in ("host_delivery", "settlement"):
            return dict(action="reconcile_usage_receipts", storage=strategic["host_status"],
                        committed=meter["committed_batches"], resend=False)
        if first == "checkpoint_delivery":
            return dict(action="audit_checkpoint_delivery", resend=False)
        if first == "table_task":
            task = report["table_task"]
            stage = "task_release" if "unconfirmed" in task["resources"].values() else task["failed_stage"]
            return dict(action="audit_" + stage, resources=task["resources"], resend=False)
        return dict(action="audit_" + first)

    host = meter["storage"]
    tail = host["after_stop_ns"]
    gap = tail - meter["after_stop_ns"] - host["host_collection_ns"]
    if "checkpoint_delivery" in report:
        spans = report["checkpoint_delivery"]["usage_stages_ns"]
    else:
        spans = dict(writer=meter["after_stop_ns"], before_collection=gap, host_read=host["host_collection_ns"])
    require(min(spans.values()) >= 0 and sum(spans.values()) == tail, "unreconciled usage delivery clock")
    capacity = dispatch["capacity_review"]
    if capacity["review_first"] in ("review_profile_attribution", "review_deadline_headroom"):
        return dict(action=capacity["review_first"])
    # If spare slots cannot even cover the trial, prioritize the measured handoff over a hypothetical transfer.
    if strategic["budget"]["spare_slots"] < strategic["budget"]["required_isolated_slots"]:
        stage = max(spans, key=spans.get)
        return dict(action="trace_usage_" + stage, stages_ns=spans, after_stop_ns=tail,
                    deferred_capacity_check=capacity["review_first"], cause="unverified")
    return dict(action=capacity["review_first"], placement_checks=capacity["placement_checks"])


def accounts(report, decision):
    feedback, execution = report["training_feedback"], report["execution"]
    attempts, effective = feedback["attempted"], feedback["effective"]
    alarms = decision["resources"]["workload"]["protected_requests"]
    return dict(
        harness=dict(cpu_scope=feedback["cpu_scope"], attempts=attempts["updates"],
                     samples=attempts["samples"], tool_calls=attempts["tool_calls"],
                     total_update_cpu_ns=attempts["update_cpu_ns"],
                     uncredited_cpu_ns=attempts["update_cpu_ns"]-effective["update_cpu_ns"],
                     effective_steps=effective["updates"], effective_samples=effective["samples"],
                     effective_reward=effective["reward_sum"], credited_events=feedback["credited_events"]),
        local=dict(action=execution["action"], commands=execution["commands"], on_time=execution["on_time"],
                   included_in_order=True, improvement=None),
        global_delivery=dict(qualified_lab_orders=int(report["lab_accepted"]),
                             protected=alarms, on_time_protected=alarms-report["late"],
                             on_time_commands=decision["ordinary_on_time"], commands=decision["commands"],
                             customer_settled=False, improvement=None),
        credited_improvements=[])


def propose_boundary_check(local):
    """One proposed change to how a review chooses a target, using seen development evidence only."""
    spans = local["stages_ns"]
    other = local["after_stop_ns"] - spans["host_read"]
    if other <= spans["host_read"]:
        return None
    # An idealized zero-cost reader still leaves the other intervals. No speedup is measured.
    return dict(version="order-review-priority/boundary-challenge-v1",
                rule="subtract_target_interval_before_proposing_reader_change",
                change="challenge_reader_only_proposal_if_remaining_tail_exceeds_read_time",
                question="Would eliminating host read time alone remove most of the post-stop interval?",
                fixed_other_intervals_ns=other, maximum_removable_ns=spans["host_read"],
                falsifier="on independently timed handoffs host_read_ns >= remaining_ns",
                stop_if="unpaired clocks, changed durability, resource budget or service violation",
                status="human_design_review_only")


def change_review(frozen, strategic, local):
    """A decision on the service cannot approve or discredit a proposal method."""
    ids = frozen["identity"]
    policy = dict(decision="veto_change" if strategic["veto"] else "retain",
                  veto=strategic["veto"], missing=["independent_service_control", "authorized_trial"],
                  rollback_to=ids["policy_sha256"], fresh_grant_required=True, applied=False)
    goal = dict(decision="retain", rollback_to=ids["goal_sha256"], suggestion=None)
    candidate = None
    if strategic["scope"] == "evidence_only" and "stages_ns" in local:
        candidate = propose_boundary_check(local)
        if frozen["goal"]["host_tail_deadline_ns"] is None:
            goal["suggestion"] = dict(
                change="consider_a_separate_stop_to_host_receipt_budget", scope=frozen["goal"]["contract"],
                observed_unbudgeted_ns=local["after_stop_ns"], incremental_cost=None,
                human_review=["business_owner", "billing_owner"],
                require=["customer_terms", "deadline", "opportunity_cost", "start_and_expiry"],
                effective="future_windows_only_after_approval", rescore_history=False)

    # The order contains no independent proposals or unseen judgments. Never accept a pair
    # or a self-reported score from its producer. These are design requirements, not trials.
    method = dict(decision="retain", rollback_to=ids["proposer"], rollback_scope="future_proposals_only",
                  candidate=candidate, approved_by=None, veto=["seen_run_ineligible_for_method_credit"],
                  missing=["independent_seals_from_same_start", "equal_search_budget",
                           "paired_unseen_windows", "failures_retries_abstentions_and_total_cost",
                           "independent_review_across_starts"], gain=None)
    if candidate:
        method["comparison_design"] = dict(
            frozen_binding=frozen["binding_sha256"], exclude_seen_run=ids["run"],
            goal_sha256=ids["goal_sha256"], baseline_sha256=ids["policy_sha256"],
            edits=[dict(proposer=p, edit_from=ids["policy_sha256"], proposed_output=label)
                   for p, label in ((ids["proposer"], "S1"), (candidate["version"], "S2"))],
            equal_limits=["model", "tools", "context", "candidates", "wall_time", "compute", "review_cost"],
            evaluator=ids["scorer"], paired_order="randomized_after_sealing_S1_S2",
            score_against="S0", outcome="qualified_improvements_per_full_cost",
            independent_signoff_required=True, authorized=False)
    return dict(goal=goal, policy=policy, proposer=method)


def review(report, decision):
    frozen = freeze(report, decision)
    strategic = strategy(report, decision, frozen["goal"])
    local = local_review(report, decision["dispatch"], strategic)
    changes = change_review(frozen, strategic, local)
    # Bind the entire review, including the rejected alternatives, to the small delivery task.
    ledger = accounts(report, decision)
    evidence = dict(strategic=strategic, local=local, changes=changes, accounts=ledger)
    task = dict(binding_sha256=frozen["binding_sha256"], scope=strategic["scope"],
                executed_action=report["execution"]["action"], business_action=decision["dispatch"]["next_action"],
                action=local["action"], evidence_sha256=digest(evidence),
                veto=strategic["veto"], unverified=strategic["unverified"],
                policy=changes["policy"]["decision"], proposer=changes["proposer"]["decision"],
                read_only=True)
    return dict(frozen=frozen, **evidence, task=task, evidence_use="seen_order_only",
                model_supervision=False, recursive_gain=None, release=False)


def opinion_facts(order, report, decision):
    """Recount the original client receipts, including the intake before the second probe."""
    review = decision["evolution"]
    goal = review["frozen"]["goal"]
    protected, fallback = [], 0
    for alarm, primary in zip(order["alarms"], order["primary_checks"]):
        require(alarm[0] == primary["phase"], "wrong primary observation")
        start = order["inflight"]["arrival"] if alarm[0] == "other_free" else primary["due"]
        protected.extend([alarm[5] - start] * len(alarm[6]))
        if primary["decision"] != "responding":
            fallback += len(alarm[6])
    ordinary = sum(row[7] for row in order["api"] if row[6] - row[2] <= goal["ordinary_ns"])
    # The repeated cancellation is a retry of one event, not a second credit.
    units = {row["line"]["event"]: row["line"]["units"] for row in order["order"]["meter"]}
    host = order["usage_delivery"]
    budget = review["strategic"]["budget"]
    require(max(protected) <= goal["protected_ns"] and max(protected)/1e6 == report["max_alarm_ms"]
            and len(protected) == decision["resources"]["workload"]["protected_requests"]
            and fallback == decision["resources"]["fallback_dispatch"]["delivered_requests"]
            and ordinary == decision["commands"] == decision["ordinary_on_time"]
            and host["seal"]["batches"] == len(order["api"]) == report["metering"]["committed_batches"]
            and sum(units.values()) == report["billed_steps"] == goal["net_steps"], "delivery mismatch")
    delivery = dict(protected_on_time=len(protected), protected_deadline_ns=goal["protected_ns"],
                    fallback_included=fallback, max_alarm_ns=max(protected),
                    ordinary_on_time=ordinary, ordinary_deadline_ns=goal["ordinary_ns"],
                    host_batches=len(order["api"]), net_steps=sum(units.values()),
                    spare_slots=budget["spare_slots"], required_isolated_slots=budget["required_isolated_slots"])
    bound, spans = receipt_bound(order, report, decision)
    return delivery, bound, spans


def usage_order(order):
    """The host sealed this order before the checkpoint fetch and guest task."""
    return {k: v for k, v in order.items() if k not in ("checkpoint_delivery", "table_task")}


def receipt_bound(order, report, decision):
    """Reconcile the eight original intervals with the archived longest-interval task."""
    from order_checkpoint import timeline

    review = decision["evolution"]
    spans = timeline(usage_order(order), order["checkpoint_delivery"]["clocks"])
    tail = order["usage_delivery"]["received_ns"] - order["stop_ns"]
    gap = spans["writer_exit_and_wait"]
    require(spans == review["local"]["stages_ns"] == report["checkpoint_delivery"]["usage_stages_ns"]
            and tail == sum(spans.values()) == review["local"]["after_stop_ns"]
            and gap == max(spans.values()), "wrong review interval")
    bound = dict(after_stop_ns=tail, host_read_ns=spans["host_read"], max_effect_ns=gap,
                 remaining_ns=tail-gap, can_halve_total=2*gap >= tail)
    return bound, spans


def review_binding(report, decision, manifest_sha256):
    evolution = decision["evolution"]
    frozen, strategy, task = (evolution[k] for k in ("frozen", "strategic", "task"))
    ids = frozen["identity"]
    evidence = {k: evolution[k] for k in ("strategic", "local", "changes", "accounts")}
    require(task == report["review_task"] == decision["dispatch"]["review_task"]
            and task["action"] == evolution["local"]["action"] == "trace_usage_writer_exit_and_wait"
            and task["scope"] == strategy["scope"] == "evidence_only" and task["read_only"] is True
            and not (task["veto"] or task["unverified"] or strategy["experiment_allowed"])
            and task["evidence_sha256"] == digest(evidence)
            and task["binding_sha256"] == frozen["binding_sha256"] == digest(ids)
            and ids["goal_sha256"] == digest(frozen["goal"]) and ids["policy_sha256"] == digest(frozen["start"]),
            "not the verified read-only task")
    return dict(run=report["run"], revision=report["revision"], manifest_sha256=manifest_sha256,
                binding_sha256=task["binding_sha256"], goal_sha256=ids["goal_sha256"],
                policy_sha256=ids["policy_sha256"], task=task["action"], evidence_sha256=task["evidence_sha256"])


def check_opinion(note, report, decision, order, manifest_sha256):
    """Check one proposed split of a verified historical interval. Never execute or score it."""
    evolution = decision["evolution"]
    strategy, task = evolution["strategic"], evolution["task"]
    binding = review_binding(report, decision, manifest_sha256)
    # Interior boundaries on the successful path of blackout_live.run -> outage_host.control -> order.sh.
    # Neither return time is in the archive. The proposer chooses the cut and which side to challenge.
    require(report["revision"] == "5e70cd33b2d4b4c12707dd80a0b1fa78ab6d7816", "unreviewed execution path")
    delivery, bound, spans = opinion_facts(order, report, decision)
    cuts = {
        "review_return_ns": ("容器内复核返回前", "复核返回后至复制开始"),
        "exec_wait_return_ns": ("宿主确认执行结束前", "宿主确认后至复制开始"),
    }
    question = note["question"]
    first, second = question["suspected_longer"], question["alternative"]
    for point, labels in cuts.items():
        before, after = ["ready_ns", point], [point, "copy_start_ns"]
        if (first, second) == (before, after):
            break
        if (first, second) == (after, before):
            labels = labels[::-1]
            break
    else:
        raise ValueError("not a partition at a known missing observation")
    # timeline() builds these in strictly increasing clock order. Exclusion is temporal, not causal.
    stages = list(spans)
    later = stages[stages.index("writer_exit_and_wait")+1:]
    outside = question["outside_interval"]
    require(point not in order["checkpoint_delivery"]["clocks"] and outside
            and outside == [name for name in later if name in outside], "unsupported interval exclusion")
    closeout = decision["business_closeout"]
    blockers = {k: closeout[k] for k in ("provider", "recipient", "external_invoice", "pending_tools")}
    blockers["missing_trial_grants"] = [key for key in ("experiment_authorization", "isolated_lease")
                                         if key in strategy["budget"]["missing"]]
    # Closed contract, including nested objects. No author, prose, requested action, approval or score.
    expected = dict(schema="order-opinion/v1", binding=binding, delivery=delivery, blockers=blockers,
                    question=dict(suspected_longer=first, alternative=second,
                                  refute_if="suspected_duration_le_alternative",
                                  outside_interval=outside, additional_marks=1, incremental_cost=None,
                                  stop_if=["no_fresh_grant", "paused", "unpaired_clocks", "rerun_required",
                                           "service_or_durability_change"]),
                    fixed_other_intervals=bound)
    require(same(note, expected), "unsupported request or mismatched evidence")

    reviews = seen_reviews(report, decision)
    return dict(status="pending_human_review", opinion_sha256=digest(note), binding=binding,
                delivery=delivery, fixed_other_intervals=bound, closeout=closeout,
                missing_trial_grants=blockers["missing_trial_grants"],
                service=task["executed_action"], trial_authorized=strategy["budget"]["trial_authorized"],
                test=expected["question"], observed_ns=None, cause=evolution["local"]["cause"],
                later_stages_ns={name: spans[name] for name in outside},
                hypothesis=f"仅比较就绪至复制开始。若{labels[0]}的用时不超过{labels[1]}，否决假设。",
                reviews=reviews, historical_model_supervision=evolution["model_supervision"],
                holdout_eligible=False, credited_improvements=[], recursive_gain=None,
                live_authority=False, release=False)


def seen_reviews(report, decision):
    evolution = decision["evolution"]
    changes = evolution["changes"]
    require(evolution["evidence_use"] == "seen_order_only"
            and changes["proposer"]["comparison_design"]["exclude_seen_run"] == report["run"]
            and not (decision["release"] or decision["live_authority"] or evolution["accounts"]["credited_improvements"])
            and evolution["recursive_gain"] is None, "not a seen, uncredited review")
    owners = dict(goal=changes["goal"]["suggestion"]["human_review"],
                  policy=["business_owner", "platform_owner", "billing_owner"], proposer=["independent_reviewer"])
    reviews = {}
    for kind, people in owners.items():
        original = changes[kind]
        reviews[kind] = dict(decision=original["decision"], rollback_to=original["rollback_to"],
                             veto=original.get("veto", []), human_review=people)
    return reviews


def export_binding(site, order, report, decision):
    """Both orders exported identical bytes. Identify the source by its grant and billed writer."""
    from order_compat import source

    machine = source(order)  # Compare calibration, all four committed states and the final reference.
    log = order["checkpoint_delivery"]
    clocks, plan = log["clocks"], log["decision"]
    receipt = report["checkpoint_delivery"]
    grant, origin = site["checkpoint_grant"], receipt["origin"]
    export = order["state_audit"]["export"]
    training = decision["resources"]["training_review"]
    charge = training["charges"][-1]
    # Keep each sealed origin intact, including the trajectory only where it was recorded.
    target = dict(grant=grant, origin=origin, clocks_sha256=digest(clocks), bytes=export["bytes"],
                  host_received_ns=order["usage_delivery"]["received_ns"],
                  host_namespace=site["usage_store"]["host_namespace"])
    require(receipt == decision["checkpoint_delivery"] and receipt["status"] == "received"
            and receipt["decision_sha256"] == digest(plan) and plan["target_sha256"] == digest(target)
            and origin == plan["origin"] and origin["order_sha256"] == digest(usage_order(order))
            and origin["admission_sha256"] == report["sha256"]["admission"]
            and origin["scope"] == grant["scope"] == [training["tenant"], training["project"], report["run"]]
            and origin["revision"] == grant["revision"] == report["revision"]
            and grant["boot"] == site["boot"] == machine["boot"]
            and export["location"] == grant["source"] == log["frame"]["source"]["location"],
            "unrelated source readback or clock")
    require(origin["model_sha256"] == order["reference"]["digest"] and origin["charge"] == charge
            and charge["units"] == 1 and training["run"] == report["run"]
            and charge["event"] == report["training_feedback"]["credited_events"][-1] == "step-4"
            and report["billed_steps"] == training["net_units"] == charge["step"] == export["step"] == 4
            and charge["owner"] == export["owner"] and charge["epoch"] == export["epoch"]
            and export["lease"] == "released" and [export["owner"], export["epoch"], "released"] in order["leases"]
            and charge["checkpoint_sha256"] == export["sha256"] == plan["sha256"]
            and order["steps"][-1] == [4, export["owner"], export["epoch"], export["sha256"]]
            and 0 < export["bytes"] == plan["bytes"] == receipt["sent_bytes"] == receipt["received_bytes"],
            "export is not the billed final checkpoint")
    return dict(boot=grant["boot"], source_file=export["location"]["file"], charge=charge,
                bytes=export["bytes"], target_sha256=plan["target_sha256"],
                matched_calibration_steps=len(machine["baseline"]), reference_sha256=origin["model_sha256"])


def preparation_review(site, order, report, decision, prepare_ns, gap):
    """Partition prepare_order at the source's durable readback, never the recipient's."""
    binding = export_binding(site, order, report, decision)
    finished = order["inference"]["persistence"]["finished_ns"]
    stored = order["state_audit"]["export"]["stored_ns"]
    ready = order["checkpoint_delivery"]["clocks"]["ready_ns"]
    require(type(stored) is int and finished < stored < ready, "export outside order preparation")
    parts = dict(finished_to_stored=stored-finished, stored_to_ready=ready-stored)
    require(sum(parts.values()) == prepare_ns, "unreconciled preparation clock")
    # With the longest interval hypothetically zero, hold the sibling and all other spans fixed.
    # A zero shortfall calls for no additional interval. Neither gross duration is disposable.
    limits = {name: ns-gap for name, ns in parts.items() if gap and ns >= gap}
    return dict(
        boundary="state_audit.export.stored_ns", finished_ns=finished, stored_ns=stored, ready_ns=ready,
        binding=binding, intervals_ns=parts, max_remaining_ns_if_longest_zero=limits,
        preserve=dict(finished_to_stored=["training_and_dispatch_receipts", "training_bill_and_reversals",
                                          "local_calibration", "four_committed_states", "released_lease",
                                          "checkpoint_fsync_and_readback"],
                      stored_to_ready=["planning_evidence", "four_step_reference_evaluation", "write_original_order"]),
        calibration_ns=None, reference_ns=None, additional_billed_steps=0, removable_ns=None,
        decision="hold")


def probe_plan(stages, primary, intervals, gap, *, whole=False, split=False):
    """Run an evidence selection rule. Only the first item is an original operational task."""
    queue = [primary]
    if gap == 0:
        return queue
    if whole:
        queue.extend(name for name, duration in stages.items() if name != primary and duration >= gap)
    if split:
        children = ["prepare_order." + name for name, duration in intervals.items() if duration >= gap]
        if children:
            # Children are alternative leads, never extra time on top of their parent.
            if "prepare_order" in queue:
                queue.remove("prepare_order")
            queue.extend(children)
    return queue


def contrast_review(binding, stages, preparation, gap):
    """A deterministic adaptation of Harness² §2.2 to the choice of records to inspect."""
    primary = max(stages, key=stages.get)
    parts = preparation["intervals_ns"]
    require(binding["task"] == "trace_usage_" + primary and primary != "prepare_order"
            and sum(parts.values()) == stages["prepare_order"]
            and gap == max(0, (sum(stages.values()) + 1) // 2 - stages[primary]),
            "unpaired review question")
    inputs = dict(stages=stages, primary=primary, intervals=parts, gap=gap)
    baseline = probe_plan(**inputs)
    general = probe_plan(**inputs, whole=True)
    domain = probe_plan(**inputs, split=True)
    # A domain refinement can replace a parent only when both probes support it.
    expand = general != baseline
    refine = "prepare_order" in general and domain != baseline
    chosen = probe_plan(**inputs, whole=expand, split=refine)
    trace = dict(input_sha256=digest(dict(binding=binding, **inputs)),
                 baseline=baseline, whole_stage_probe=general, readback_probe=domain,
                 selected_edits=(["screen_whole_stages"] if expand else [])
                                + (["split_at_durable_readback"] if refine else []),
                 composed=chosen, changed=chosen != baseline)
    return dict(**trace, trace_sha256=digest(trace))


def review_lessons(cases):
    """Only changed read plans can support a lesson. No automatic cross-order adoption."""
    require(len({c["binding"]["run"] for c in cases}) == len(cases)
            and len({c["binding"]["manifest_sha256"] for c in cases}) == len(cases),
            "duplicate evidence for method review")
    candidates = []
    for case in cases:
        trace = case["contrast"]
        if trace["changed"]:
            candidates.append(dict(
                source_run=case["binding"]["run"], trace_sha256=trace["trace_sha256"],
                trigger="longest_stage_insufficient_for_diagnostic_target",
                edits=trace["selected_edits"], scope="stop_to_receipt_review_only",
                recheck=["fresh_order_binding", "same_clock_boundaries", "required_work_and_durability"],
                reject_if="no_additional_supported_interval_or_changed_service_constraints"))
    return dict(candidate_lessons=candidates, next_start="original_review_rule",
                automatic_reuse=False, adopted=[], effect_verified=False)


def priority_case(site, order, report, decision, manifest_sha256):
    """Challenge a proposed saving, without changing the original choice of what to observe."""
    binding = review_binding(report, decision, manifest_sha256)
    bound, spans = receipt_bound(order, report, decision)
    reviews = seen_reviews(report, decision)
    evolution = decision["evolution"]
    changes = evolution["changes"]
    method = changes["proposer"]
    reader = method["candidate"]
    reviews["goal"].update(require=changes["goal"]["suggestion"]["require"],
                           deadline_ns=evolution["frozen"]["goal"]["host_tail_deadline_ns"])
    reviews["policy"].update(missing=changes["policy"]["missing"],
                             fresh_grant_required=changes["policy"]["fresh_grant_required"])
    reviews["proposer"].update(missing=method["missing"], rollback_scope=method["rollback_scope"],
                               original_candidate=reader["version"], original_rule=reader["rule"])

    # On an odd-length interval a saving rounded down would miss the diagnostic target by 1 ns.
    required = (bound["after_stop_ns"] + 1) // 2
    longest = max(spans, key=spans.get)
    gap = max(0, required - bound["max_effect_ns"])
    preparation = preparation_review(site, order, report, decision, spans["prepare_order"], gap)
    contrast = contrast_review(binding, spans, preparation, gap)
    others = {k: spans[k] for k in contrast["whole_stage_probe"][1:]}
    return dict(binding=binding, reviews=reviews, service=evolution["task"]["executed_action"],
                stages_ns=spans, longest=longest, preparation=preparation, contrast=contrast,
                after_stop_ns=bound["after_stop_ns"], minimum_saving_ns=required,
                maximum_saving_ns=bound["max_effect_ns"], remaining_if_zero_ns=bound["remaining_ns"],
                shortfall_ns=gap, verdict="impossible" if gap else "not_ruled_out_by_arithmetic",
                next_evidence=dict(scope="existing_records_only", new_marks_allowed=0,
                                   review_queue=contrast["composed"],
                                   question="verify_removable_share_of_longest_and_one_preparation_interval" if gap
                                   else "verify_removable_share_of_longest_and_cost",
                                   missing=["independent_work_timings", "equivalent_audit_and_durability",
                                            "net_saving_after_full_cost"],
                                   single_other_intervals_covering_shortfall_ns=others),
                cause=evolution["local"]["cause"], measured_saving_ns=None, incremental_cost=None,
                holdout_eligible=False)


def review_transfer(review, pin, site, order, report, decision, hashes):
    """Test applicability on a separately pinned, older receipt. Never re-grade it."""
    run = report["run"]
    source, dispatch = decision["resources"]["source"], decision["dispatch"]
    inputs = {key: hashes[key] for key in ("admission", "order")}
    require(run == site["run"] == order["order"]["run"] == decision["run"] == source["run"]
            and report["revision"] == site["revision"] == order["commit"] == decision["revision"]
            and source["revision"] == report["revision"]
            and site["boot"] == source["boot"] == order["state_audit"]["machine"]["boot"]
            and inputs == report["sha256"] == source["sha256"] and decision["receipt_sha256"] == hashes["delivery"]
            and dispatch["execution"]["site"]["boot"] == site["boot"]
            and dispatch["execution"]["site"]["admission_sha256"] == hashes["admission"]
            and report["execution"] == dispatch["execution"] and report["metering"] == dispatch["metering"]
            and report["lab_accepted"] is decision["lab_accepted"] is True
            and decision["business_closeout"]["decision"] == "hold"
            and decision["live_authority"] is decision["release"] is site["write_allowed"] is False,
            "unbound compatibility evidence")

    host, meter = order["usage_delivery"], report["metering"]
    stop, finished = order["stop_ns"], order["inference"]["persistence"]["finished_ns"]
    start, received = host["started_ns"], host["received_ns"]
    storage = meter["storage"]
    require(stop < finished < start < received and storage["status"] == "received"
            and finished - stop == meter["after_stop_ns"] and received - stop == storage["after_stop_ns"]
            and received - start == storage["host_collection_ns"], "unpaired receipt clocks")
    spans = dict(writer=finished-stop, before_collection=start-finished, host_read=received-start)
    primary = max(spans, key=spans.get)
    gap = max(0, (received-stop+1)//2 - spans[primary])
    # A coarse interval cannot stand in for its unobserved subintervals.
    clocks = order.get("checkpoint_delivery", {}).get("clocks", {})
    absent = [name for name, record, key in (
        ("state_audit.export.stored_ns", order["state_audit"].get("export", {}), "stored_ns"),
        ("checkpoint_delivery.clocks.ready_ns", clocks, "ready_ns"),
        ("checkpoint_delivery.clocks.copy_start_ns", clocks, "copy_start_ns"),
    ) if key not in record]
    require(absent and "evolution" not in decision and "review_task" not in report,
            "expected the pre-review archive")
    method = review["method_review"]
    require(run not in method["excluded_seen_runs"] and not method["promotion_allowed"],
            "self-transfer or unexpected approval")
    checks = []
    for lesson in method["experience"]["candidate_lessons"]:
        origins = [c for c in review["cases"] if c["binding"]["run"] == lesson["source_run"]]
        require(len(origins) == 1, "unrelated lesson source")
        trace = origins[0]["contrast"].copy()
        require(trace.pop("trace_sha256") == digest(trace) == lesson["trace_sha256"]
                and trace["changed"] and trace["selected_edits"] == lesson["edits"]
                and lesson["scope"] == "stop_to_receipt_review_only"
                and lesson["trigger"] == "longest_stage_insufficient_for_diagnostic_target",
                "unbound lesson")
        veto = ["unpaired_clock_boundaries", "no_frozen_goal_or_policy_start"]
        if not gap:
            veto.append("trigger_not_met")
        checks.append(dict(source_run=lesson["source_run"], trace_sha256=lesson["trace_sha256"],
                           trigger_met=bool(gap), veto=veto, reuse_allowed=False))
    return dict(run=run, revision=report["revision"], manifest_sha256=pin, mode="seen_archive_compatibility_only",
                stages_ns=spans, shortfall_ns=gap, unavailable=absent, checks=checks,
                review_queue=probe_plan(spans, primary, {}, gap), decision="retain_original_scope",
                service=dispatch["execution"]["action"],
                customer_closeout=decision["business_closeout"]["decision"], holdout_eligible=False,
                new_marks_allowed=0, live_authority=False, release=False)


def priority_review(cases):
    """Seen counterexamples can veto a promise. They cannot select a better proposer."""
    first, second = (c["binding"] for c in cases)
    counterexamples = [c["binding"]["run"] for c in cases if c["shortfall_ns"]]
    same_start = first["policy_sha256"] == second["policy_sha256"]
    return dict(
        read_only=True, diagnostic="halve_stop_to_receipt_with_other_intervals_fixed", customer_target=False,
        same_goal=first["goal_sha256"] == second["goal_sha256"],
        same_policy_start=same_start,
        same_longest=cases[0]["longest"] == cases[1]["longest"],
        longest_only_promise="reject" if counterexamples else "unproven", counterexamples=counterexamples,
        cases=cases,
        candidate=dict(version="order-review-priority/target-bound-v1", status="human_design_review_only",
                       rule="screen_longest_against_required_saving_per_order_before_selecting_evidence",
                       stop_if=["unpaired_clocks", "other_intervals_change", "service_or_durability_change"],
                       falsifier="no increase in qualified improvements per full cost on independently sealed, "
                                 "equal-budget unseen pairs from the same start"),
        method_review=dict(experience=review_lessons(cases),
                           excluded_seen_runs=[first["run"], second["run"]], equal_budget_holdout=False,
                           veto=["seen_orders"] + ([] if same_start else ["different_policy_starts"]),
                           promotion_allowed=False, decision="retain", credited_improvements=[], recursive_gain=None),
        change_observation_scope=False, experiment_allowed=False, live_authority=False, release=False)
