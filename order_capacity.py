"""Conditional FFN and cache screens for one archived four-cell review. No device or model loading."""
from alarm_review import require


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


def model_screen(model, kv, capacity_bytes, margin_ns):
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
        example=dict(ffn_shortfall_bytes=max(0, resident_bytes - capacity_bytes),
                     decision="exclude_ffn_too_large" if resident_bytes > capacity_bytes else "retain_for_full_sizing"),
        local_kv=dict(layout=kv["text_backbone"], bytes_per_element=kv["bytes_per_element"],
                      bytes_per_position=kv["bytes_per_position"], cached_tokens=positions, bytes=kv["kv_bytes"]),
        serial_copy=dict(assumption=kv["assumption"], bytes_per_copy=kv["kv_bytes"],
                         link_gbps_assumed=kv["link_gbps_assumed"], floor_ns_per_copy=kv["link_floor_ns"],
                         standalone_example=kv["standalone_example"], added_to_slowest_request=extra,
                         decision="review_path" if fits else "exclude_added_serial_copy"))


def screen(decision):
    resources = decision["resources"]
    review = resources["engine_review"]
    summary = review["summary"]
    hardware = resources["trial"]["hardware"]
    require(summary["read_only"] is True and summary["trial_slots"] == summary["comparable_cells"] == 0
            and hardware["profile_bound"] is False and summary["migration_allowed"] is False
            and decision["live_authority"] is decision["release"] is False and decision["engine_trial"] == "hold",
            "expected the archived no-profile hold")
    pairs = [(c["model"], c["engine"]) for c in review["cells"]]
    require(len(pairs) == 4 and set(pairs) == {(m, e) for m in CONFIG for e in PEER}, "incomplete matrix")
    cards, gib_per_card = 8, 64
    capacity = cards * gib_per_card * 2**30
    models = {name: model_screen(name, review["conditional_kv"][name], capacity, summary["min_delivery_margin_ns"])
              for name in CONFIG}
    cells = []
    for cell in review["cells"]:
        name, engine = cell["model"], cell["engine"]
        require(cell["project_measurement"] == "unverified" and cell["comparable"] is False,
                "unexpected project measurement")
        ref = REFERENCE[name]
        cells.append(dict(**cell, compare_same_model_with=PEER[engine], excluded_reference=ref,
                          exclusion_reason=review["excluded_benchmarks"][ref],
                          installation_example=models[name]["example"]["decision"],
                          extra_kv_copy=models[name]["serial_copy"]["decision"], admission="hold"))
    return dict(
        read_only=True, live_authority=False, release=False,
        original=dict(service=summary["service_action"], first=decision["dispatch"]["review_task"]["action"],
                      deferred=decision["evolution"]["local"]["deferred_capacity_check"],
                      hardware_status=hardware["status"], profile_bound=hardware["profile_bound"],
                      migration_allowed=summary["migration_allowed"], trial=decision["engine_trial"],
                      trial_slots=summary["trial_slots"], comparable_cells=summary["comparable_cells"]),
        installation_example=dict(cards=cards, GiB_per_card=gib_per_card, aggregate_bytes=capacity,
                                  replicas=1, offload=False, all_experts_resident=True, site_inventory=False),
        assumptions=dict(scope="text_gate_up_down_only", ops_per_mac=2, batch=1, prefix_sharing=False,
                         decode_weight_reads_per_active_weight=1, cross_step_weight_cache=False,
                         excluded=["attention", "router", "vocabulary", "kv", "scales", "packing", "alignment",
                                   "replication", "fragmentation", "workspace", "vision", "audio"]),
        references_as_of=review["references_as_of"], cells=cells, models=models,
        blocked=dict(admission=decision["missing"] + ["full_model_per_device_fit", "verified_engine_and_weights"],
                     comparison=review["missing_for_comparison"] + ["matched_parallelism"],
                     throughput_per_stage=["effective_ops_s_at_precision", "full_ops_per_unit", "usable_memory_Bps",
                                           "actual_memory_bytes_per_unit", "usable_link_gbps",
                                           "topology_and_critical_link_bytes_per_unit", "quality_and_client_slo"],
                     attainment=["qualified_units_per_s", "same_scope_ceiling"]),
        throughput_ceiling=None, promised_throughput=None, attainment=None)
