"""Conditional FFN and cache screens for one archived four-cell review. No device or model loading."""
from alarm_review import require, same
from inference_receipt import review as review_inference, review_lanes
from order_resources import capacity_review
from order_work import control_work
from training_service import review as review_training_service


# Config identities and matrix implementations are documented in docs/engine-lab.md.
# These hashes identify architecture files, never the deployed weights or their quantizer.
A = "DeepSeek-R1-0528-W8A8"
B = "MiniCPM-o-4_5"
CONFIG = {
    A: dict(revision="4236a6af538feda4548eca9ab308586007567f52",
            sha256="79ddea672a62e95d3f0be27be434375538e1988975971cffcf87c96c1de84a65",
            precision_assumed="W8A8", bytes_per_weight=1, hidden=7168, dense_layers=3, dense_width=18432,
            expert_width=2048, routed=256, selected=8, shared=1),
    B: dict(revision="fb09628e98b1f55d8d5b863e0eccfcdd11bff499",
            sha256="b0c03cf9f0cfc1178ade50e4ba62727ca7a77aa6a6a71eda6668d8f289e96c1d",
            precision_assumed="BF16", bytes_per_weight=2, hidden=4096, dense_layers=36, dense_width=12288),
}
REFERENCE = {A: "vllm_ascend_0.13.0_128k_pd", B: "OpenBMB_4_5_BF16"}
PEER = {"vLLM Ascend": "SGLang Ascend", "SGLang Ascend": "vLLM Ascend"}


def cpu_control(order, receipt, resources):
    """Recover the client batch and overlap evidence without inferring candidate cache demand."""
    usage = review_inference(order, receipt["run"])
    work = control_work(order, receipt)
    lanes = review_lanes(order, receipt)
    training = review_training_service(order, receipt, resources["training_review"],
                                       resources["fallback_dispatch"]["training"])
    require(same(usage, receipt["inference"]) and same(usage, resources["workload"]["inference"])
            and same(work, resources["work_bounds"]) and same(lanes, receipt["lanes"])
            and same(training, resources["training_service"]) and training["status"] == "on_time",
            "unbound CPU workload or concurrency evidence")
    # The client has a batch in flight from send until its final token returns.
    rows = order["api"]
    gap = min(right[3] - left[6] for left, right in zip(rows, rows[1:]))
    require(gap >= 0, "unexpected overlap between ordinary CPU batches")
    target = work["target"]
    return dict(scope=work["scope"], model=work["model"], path=work["path"], batches=work["batches"],
                commands=usage["commands"], on_time_commands=usage["on_time_commands"],
                commands_per_batch=work["commands_per_batch"],
                input_tokens_per_command=target["input_tokens"], output_tokens_per_command=target["output_tokens"],
                prefix_lengths=[step["prefix"] for step in work["dense_estimate"]["steps"]],
                period_ns=work["offered"]["period_ns"], min_delivery_margin_ns=work["min_delivery_margin_ns"],
                peak_inflight_batches=1,
                min_last_token_to_next_send_ns=gap,
                batches_during_alarm_confirmation=lanes["completed_while_confirming"],
                training_windows=[dict(step=w["step"], complete_batches=len(w["complete_batches"]),
                                       complete_commands=w["complete_commands"]) for w in training["windows"]])


def residency(ffn_bytes, kv_bytes, cards, card_bytes):
    """One resident model and one logical cache. No per-device placement is assumed."""
    capacity = cards * card_bytes
    minimum = ffn_bytes + kv_bytes
    shortfall = max(0, minimum - capacity)
    return dict(ffn_shortfall_bytes=max(0, ffn_bytes - capacity),
                minimum_resident_bytes=minimum, minimum_cards=(minimum + card_bytes - 1) // card_bytes,
                aggregate_shortfall_bytes=shortfall, aggregate_remaining_bytes=max(0, capacity - minimum),
                decision="exclude_ffn_plus_kv_over_capacity" if shortfall else "retain_for_full_sizing",
                next_action="stop_for_this_configuration" if shortfall else "review_per_card_shards_and_workspace")


def model_screen(model, kv, cards, card_bytes, margin_ns):
    """Count gate, up and down once per active path, and once per stored path for a single replica."""
    cfg = CONFIG[model]
    layers = kv["text_backbone"]["layers"]
    matrix_factor = 3 * cfg["hidden"]
    dense = matrix_factor * cfg["dense_layers"] * cfg["dense_width"]
    active = resident = dense
    if model == A:
        expert = matrix_factor * (layers - cfg["dense_layers"]) * cfg["expert_width"]
        active += expert * (cfg["selected"] + cfg["shared"])
        resident += expert * (cfg["routed"] + cfg["shared"])
    else:
        require(layers == cfg["dense_layers"], "incomplete dense backbone")

    resident_bytes = resident * cfg["bytes_per_weight"]
    positions = kv["cached_tokens"]
    # Only the input length is shared with the prefill example. A whole copy has its own time budget.
    extra = kv["added_to_slowest_request"]
    fits = kv["link_floor_ns"] <= margin_ns
    require(extra["budget_ns"] == margin_ns and extra["link_floor_fits"] is fits
            and extra["remaining_ns"] == margin_ns - kv["link_floor_ns"],
            "wrong serial copy budget")
    return dict(
        config=cfg, layers=layers, active_weights_per_position=active, resident_weights=resident,
        resident_ffn_bytes=resident_bytes,
        prefill=dict(text_positions=positions, ffn_ops_per_request=2 * active * positions),
        decode=dict(ffn_ops_per_output_token=2 * active,
                    conditional_weight_read_bytes_per_output_token=active * cfg["bytes_per_weight"]),
        example=residency(resident_bytes, kv["kv_bytes"], cards, card_bytes),
        local_kv=dict(layout=kv["text_backbone"], bytes_per_element=kv["bytes_per_element"],
                      bytes_per_position=kv["bytes_per_position"], cached_tokens=positions, bytes=kv["kv_bytes"]),
        serial_copy=dict(assumption=kv["assumption"], bytes_per_copy=kv["kv_bytes"],
                         link_gbps_assumed=kv["link_gbps_assumed"], floor_ns_per_copy=kv["link_floor_ns"],
                         standalone_example=kv["standalone_example"], added_to_slowest_request=extra,
                         decision="review_path" if fits else "exclude_added_serial_copy"))


def screen(order, receipt, decision):
    resources, dispatch = decision["resources"], decision["dispatch"]
    review = resources["engine_review"]
    summary = review["summary"]
    trial = resources["trial"]
    hardware = trial["hardware"]
    require(summary["read_only"] is True and summary["trial_slots"] == summary["comparable_cells"] == 0
            and summary["spare_cpu_slots"] == dispatch["additional_slots"] == dispatch["trial_slots"] == 0
            and summary["service_action"] == dispatch["execution"]["action"] == "retain_existing_service"
            and dispatch["deployment"] == trial["admission"]["mode"] == "hold" and dispatch["applied"] == 0
            and trial["evidence"]["experiment_authorization"] is trial["evidence"]["isolated_lease"] is False
            and hardware["profile_bound"] is False and summary["migration_allowed"] is False
            and decision["live_authority"] is decision["release"] is False and decision["engine_trial"] == "hold",
            "expected the archived no-profile hold")
    control = cpu_control(order, receipt, resources)
    # Reuse the archived layout rules, including each model's serial-copy veto and engine prerequisites.
    deferred = decision["evolution"]["local"]["deferred_capacity_check"]
    require(same(review, capacity_review(resources, dispatch["execution"]["site"]))
            and deferred == summary["review_first"] == "review_local_kv_residency"
            and all(summary["placement_checks"][model] == deferred for model in CONFIG),
            "unrelated local KV review")
    pairs = [(c["model"], c["engine"]) for c in review["cells"]]
    require(len(pairs) == 4 and set(pairs) == {(m, e) for m in CONFIG for e in PEER}, "incomplete matrix")
    cards, gib_per_card = 8, 64
    card_bytes = gib_per_card * 2**30
    models = {name: model_screen(name, review["conditional_kv"][name], cards, card_bytes,
                                 control["min_delivery_margin_ns"])
              for name in CONFIG}
    cells = []
    for cell in review["cells"]:
        name, engine = cell["model"], cell["engine"]
        require(cell["project_measurement"] == "unverified" and cell["comparable"] is False,
                "unexpected project measurement")
        ref = REFERENCE[name]
        example = models[name]["example"]
        cells.append(dict(**cell, compare_same_model_with=PEER[engine], excluded_reference=ref,
                          exclusion_reason=review["excluded_benchmarks"][ref],
                          installation_example=example["decision"], next_action=example["next_action"],
                          extra_kv_copy=models[name]["serial_copy"]["decision"], admission="hold"))
    return dict(
        read_only=True, live_authority=False, experiment_allowed=False, release=False,
        original=dict(service=summary["service_action"], first=dispatch["review_task"]["action"],
                      deferred=deferred, deployment=dispatch["deployment"], additional_slots=dispatch["additional_slots"],
                      hardware_status=hardware["status"], profile_bound=hardware["profile_bound"],
                      migration_allowed=summary["migration_allowed"], trial=decision["engine_trial"],
                      trial_slots=summary["trial_slots"], comparable_cells=summary["comparable_cells"]),
        cpu_control=control,
        installation_example=dict(cards=cards, GiB_per_card=gib_per_card, aggregate_bytes=cards * card_bytes,
                                  replicas=1, offload=False, all_experts_resident=True, site_inventory=False,
                                  local_kv_sequences=1, measured_candidate_concurrency=None,
                                  per_card_free_bytes=None, per_card_placement_verified=False),
        assumptions=dict(residency_scope="text_ffn_weights_plus_local_kv", ops_scope="text_gate_up_down_only",
                         ops_per_mac=2, batch=1, prefix_sharing=False,
                         decode_weight_reads_per_active_weight=1, cross_step_weight_cache=False,
                         excluded=["attention_weights", "router", "vocabulary", "scales", "packing", "alignment",
                                   "replication", "fragmentation", "workspace", "vision", "audio"]),
        references_as_of=review["references_as_of"], cells=cells, models=models,
        blocked=dict(admission=decision["missing"] + ["full_model_per_device_fit", "verified_engine_and_weights"],
                     per_card=["usable_bytes_after_reservations", "full_weight_shards_and_replication",
                               "kv_layout_shards_and_page_allocation", "peak_sequences_and_lengths",
                               "runtime_and_peak_workspace_bytes"],
                     comparison=review["missing_for_comparison"] + ["matched_parallelism"],
                     throughput_per_stage=["effective_ops_s_at_precision", "full_ops_per_unit", "usable_memory_Bps",
                                           "actual_memory_bytes_per_unit", "usable_link_gbps",
                                           "topology_and_critical_link_bytes_per_unit", "quality_and_client_slo"],
                     attainment=["qualified_units_per_s", "same_scope_ceiling"]),
        throughput_ceiling=None, promised_throughput=None, attainment=None)
