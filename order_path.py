"""Read-only dependencies of the billed checkpoint in one pinned order and its duty receipt."""
from alarm_review import require
from checkpoint_peer import binding
from domain_ops import affected
from inference_receipt import digest
from order_closeout import provider_summary
from order_resources import review_site
from placement_handoff import training_return
from table_task import inputs, removal


def training(order, resources, handoff):
    """The lease belongs to the writer, not to the later transfer or model containers."""
    returned = training_return(order)
    close = resources["resource_closeout"]
    target = close["device_review"]["target"]
    basis = close["compute_review"]["basis"]
    ledger = resources["training_review"]
    charge = ledger["charges"][-1]
    row, = [r for r in order["order"]["meter"] if r["line"]["event"] == charge["event"]]
    require(returned == resources["placement"]["training_return"]
            and all(target[k] == returned[k] == charge[k] for k in ("owner", "epoch", "step", "checkpoint_sha256"))
            and target["event"] == charge["event"] == "step-4" and charge["units"] == 1
            and row["epoch"] == charge["epoch"] and all(row["line"][k] == charge[k] for k in ("owner", "step", "units"))
            and target["order"] == resources["contract"] == order["order"]["contract"]
            and digest(target) == basis["return_sha256"] and digest(order["order"]["meter"]) == basis["meter_sha256"]
            and ledger["net_units"] == handoff["metering"]["net_units"] == 4, "unrelated lease or charge")
    leases = []
    for owner, epoch, status in order["leases"]:
        span, = [s for s in basis["leases"] if (s["owner"], s["epoch"]) == (owner, epoch)]
        leases.append(dict(owner=owner, epoch=epoch, status=status, events=span["events"], net=span["net_units"]))
    return dict(leases=leases, reversed=basis["reversed_event"], reversed_net=basis["reversed_net_units"],
                net_units=ledger["net_units"], final_charge=charge, returned=returned["free_delta"],
                commit_ack_ns=returned["commit_ack_ns"], exit_and_free_observed_ns=returned["exit_and_free_observed_ns"])


def transfer(site, order, delivery, charge, panels):
    log = order["checkpoint_delivery"]
    frame, plan = log["frame"], log["decision"]
    sent, received, disk = log["sent"], log["received"], log["disk"]
    export = order["state_audit"]["export"]
    summary = delivery["checkpoint_delivery"]
    origin = summary["origin"]
    grant = site["checkpoint_grant"]
    require(summary["status"] == "received" and grant["external"] is False
            and origin == plan["origin"] and origin["charge"] == charge and origin["scope"] == grant["scope"]
            and origin["admission_sha256"] == delivery["sha256"]["admission"]
            and all(export[k] == charge[k] for k in ("owner", "epoch", "step")) and export["lease"] == "released"
            and origin["trajectory_sha256"] == delivery["training_feedback"]["trajectory"]["trajectory_sha256"]
            and plan["frame_sha256"] == digest(frame) and plan["action"] == "fetch_once" and grant["reads"] == 1
            and digest(plan) == sent["decision_sha256"] == received["decision_sha256"] == summary["decision_sha256"]
            and export["location"] == frame["source"]["location"]
            and disk["location"] == received["location"] == frame["recipient"]["location"]
            and all(item["sha256"] == charge["checkpoint_sha256"] and item["bytes"] == panels[9]["bytes"]
                    for item in (export, sent, received, disk))
            and disk["source_unchanged"] and log["cleaned"], "checkpoint transfer mismatch")
    peers = {}
    for role, receipt in (("source", sent), ("recipient", received)):
        peer = frame[role]
        mount = peer["mount"]
        require(plan[role] == binding(peer) and receipt["endpoint"] == peer["endpoint"]
                and peer["location"] == grant[role] and mount["matches"]
                and mount["readonly"] is peer["docker_readonly"] is (role == "source"), "wrong mount or endpoint")
        peers[role] = dict(endpoint=peer["endpoint"], port=peer["port"], file=peer["location"]["file"],
                           mount_readonly=mount["readonly"], payload_bytes=receipt["bytes"])
    src, dst = frame["source"], frame["recipient"]
    require(frame["network"]["internal"] and frame["network"]["peers"] == 2
            and src["namespace"] != dst["namespace"] and src["mount"]["group"] == dst["mount"]["group"]
            and src["mount"]["kind"] == dst["mount"]["kind"], "unexpected lab topology")
    bridge = dict(**frame["network"], one_shot_read_used=True, application_read_ns=summary["payload_interval_ns"],
                  link_capacity_bps=summary["link_capacity_bps"], peers_and_bridge_cleaned=log["cleaned"])
    return [dict(stage="export", stored_ns=export["stored_ns"], sha256=export["sha256"]),
            dict(stage="send", **peers["source"]), dict(stage="internal_transfer", **bridge),
            dict(stage="receive", **peers["recipient"], host_checked_ns=disk["checked_ns"])]


def consume(order, delivery, panels):
    task = order["table_task"]
    model, guest = task["model"], task["guest"]
    loaded, predicted = model["events"]
    _, _, serial, shutdown, emulator = guest["events"]
    issued = task["permit"]
    transfer = order["checkpoint_delivery"]
    receipt = delivery["table_task"]
    require(receipt["status"] == "accepted" and issued["transfer_sha256"] == digest(transfer)
            and issued["origin"] == transfer["decision"]["origin"] and loaded["bytes"] == transfer["disk"]["bytes"]
            and loaded["mount"] == issued["recipient"] == transfer["disk"]["location"] and loaded["readonly"]
            and loaded["checkpoint"] == transfer["disk"]["sha256"] and loaded["model"] == issued["origin"]["model_sha256"]
            and loaded["version"] == panels[14]["loaded_version"] and predicted["model"] == loaded["model"]
            and serial["fields"] == inputs(model) and serial["result"] == receipt["result"] == panels[9]["result"]
            and shutdown["reason"] == "guest-shutdown" and emulator["exit_code"] == 0
            and model["removed"]["ns"] < guest["started_ns"], "unrelated consumer")
    for role in ("model", "guest"):
        worker = task[role]
        require(worker["exit_code"] == 0 and removal(worker) and panels[8][role + "_removed"] == 1
                and worker["frame"]["isolation"]["network"] == "none"
                and worker["frame"]["recipient_ro"] is (role == "model")
                and digest(worker["lease"]) == receipt[role + "_lease"]
                and all(e["lease"] == receipt[role + "_lease"] for e in worker["events"]), "unconfirmed task exit")
    return [dict(stage="readonly_load", model_version=loaded["version"], model_sha256=loaded["model"],
                 lease_sha256=loaded["lease"], command=predicted["command"],
                 container_exit=model["exit_code"], removed_ns=model["removed"]["ns"]),
            dict(stage="guest_tool", lease_sha256=serial["lease"], input_fields=serial["fields"],
                 result=serial["result"], shutdown_ns=shutdown["ns"], emulator_exit_code=emulator["exit_code"],
                 container_exit=guest["exit_code"], removed_ns=guest["removed"]["ns"],
                 image=receipt["resources"]["guest_image"])]


def shared_storage(site, order):
    """Join by boot-scoped filesystem identity, never by matching capacity or filesystem type."""
    frame = order["checkpoint_delivery"]["frame"]
    fs = site["usage_store"]["work_filesystem"]
    locations = dict(usage_receipt=order["usage_delivery"]["location"], export=order["state_audit"]["export"]["location"],
                     host_readback=order["checkpoint_delivery"]["disk"]["location"],
                     model_load=order["table_task"]["model"]["events"][0]["mount"])
    users = affected({k: [v["filesystem"]] for k, v in locations.items()}, fs)
    require(locations["usage_receipt"] == site["usage_store"]["location"] and len(users) == len(locations)
            and len({v["file"] for v in locations.values()}) == 3,
            "unbound working files")
    mount = frame["recipient"]["mount"]
    return dict(work_filesystem=fs, observed_users=users, kind=mount["kind"], transfer_mount_group=mount["group"],
                recipient_available_bytes=mount["available"], recipient_available_inodes=mount["inodes"],
                contract_quota_bytes=None)


def customer_dependencies(resources, boundary, provider, business):
    """Reverse only the decisions that need each binding. Physical incident impact is unknown."""
    close = resources["resource_closeout"]
    device, volume = (resources["contract"][key] for key in ("device", "volume"))
    links = close["unverified_bindings"]
    missing = provider["missing"]
    route = boundary["blocked_by"]["change_route"]
    require(links[volume] == boundary["blocked_by"]["move_volume"] and "network_element_path" in route
            and "bound_device_release" in missing["compute"] and "bound_device_release" in missing["network"]
            and business["pending_tools"] == ["repair"] and not business["resend_allowed"], "wrong closeout scope")

    # A paid duration, metered bytes and retained objects each need their own evidence.
    nodes = {
        device: ("云管", [*links[device], "allocation_id"]),
        volume: ("存储", [*links[volume], "filesystem_identity"]),
        "network_element_path": ("网管", route),
        "failure_domains": ("网管、云管、存储与值班长",
                            ["second_end_to_end_route", "same_revision_shared_risks", "fresh_failover_probe"]),
        "stream_budget": ("业务与产品负责人", ["service_target_and_priority", "per_stream_demand",
                                             "fresh_capacity_after_reservations", "volume_quota", "tenant_limit"]),
        "new_grant": ("安全与租户代表", ["data_scope", "read_window", "new_stream_grant", "pause_and_revocation"]),
        "device_release": ("云管与提供方", missing["device"]),
        "compute_bill": ("计量", missing["compute"]),
        "network_bill": ("网管与计量", missing["network"]),
        "retention_bill": ("存储与计量", missing["volume"]),
        "customer_receipts": ("接收方与账务", ["recipient_ledger", "external_invoice"]),
        "repair": ("业务与工单接收方", ["original_ticket_receipt"]),
    }
    physical = [device, "network_element_path", volume]
    release = [device, "device_release"]
    needs = {
        "confirm_independent_paths": [*physical, "failure_domains"],
        "dispatch_checkpoint_stream": [*physical, "stream_budget", "new_grant"],
        "confirm_physical_release": release,
        "confirm_compute_stop": [*release, "compute_bill"],
        "settle_network": [*release, "network_element_path", "network_bill"],
        "settle_retention": [volume, "retention_bill"],
        "resend_repair": ["repair"],
    }
    needs["close_customer_order"] = [*needs["confirm_compute_stop"], *needs["settle_network"],
                                     *needs["settle_retention"], "customer_receipts", *business["pending_tools"]]
    unbound = {name: dict(owner=owner, missing=gaps, blocks=affected(needs, name))
               for name, (owner, gaps) in nodes.items() if gaps}
    blocked = {action: [node for node in needs[action] if node in unbound]
               for action in ("confirm_independent_paths", "dispatch_checkpoint_stream")}
    return unbound, blocked


def review(admission, order, delivery, decision, handoff):
    resources, dispatch = decision["resources"], decision["dispatch"]
    duty = handoff["review"]
    panels = {p["id"]: p["values"] for p in handoff["monitoring"]["panels"]}
    contract = resources["contract"]
    scope = [contract["tenant"], contract["number"], admission["run"]]
    require(scope == order["routing"]["decision"]["scope"] == admission["checkpoint_grant"]["scope"]
            and scope[-1] == duty["binding"]["run"] == order["order"]["run"] == decision["run"] == delivery["run"]
            and admission["boot"] == resources["source"]["boot"] == order["state_audit"]["machine"]["boot"]
            and duty["binding"]["evidence_sha256"] == delivery["review_task"]["evidence_sha256"]
            and duty["closeout"] == decision["business_closeout"] and duty["closeout"]["decision"] == "hold"
            and duty["release"] is duty["live_authority"] is decision["release"] is decision["live_authority"] is False
            and not any(panels[11].values()), "unrelated order or unexpected authority")
    boundary = review_site(admission, delivery["sha256"]["admission"], order, resources["placement"])
    execution = delivery["execution"]
    require(boundary == execution["site"] == order["routing"]["decision"]["site"]
            and boundary["spare_cpu_slots"] == duty["delivery"]["spare_slots"] == 0
            and execution["action"] == duty["service"] == "retain_existing_service"
            and resources["fallback_dispatch"]["delivered_requests"] == panels[4]["fallback"]
            and execution["on_time"] == panels[4]["after_decision"]
            and execution["last_receipt_ns"] < order["usage_delivery"]["received_ns"]
            < order["checkpoint_delivery"]["frame"]["start_ns"], "wrong service or handoff window")
    close = resources["resource_closeout"]
    provider = provider_summary(close)
    require(provider["due"] == handoff["provider_due"] and provider["zero_balance"] is None
            and provider["status"] == duty["closeout"]["provider"] == "pending", "unexpected settlement")
    logical = training(order, resources, handoff)
    charge = logical["final_charge"]
    path = [dict(stage="ray_commit", owner=charge["owner"], epoch=charge["epoch"], event=charge["event"],
                 billed_units=charge["units"]),
            *transfer(admission, order, delivery, charge, panels), *consume(order, delivery, panels)]
    unbound, blocked = customer_dependencies(resources, boundary, provider, duty["closeout"])
    require(all(blocked.values()), "unresolved site evidence expected")
    return dict(history_only=True, read_only=True, live_authority=False, apply=False, release=False,
                scope=scope, contract=contract,
                decision=dict(service=execution["action"], dispatch_checkpoint_stream="deny",
                              additional_streams_authorized=0, capacity_streams=None,
                              independent_failure_domains="unverified", blocked_by=blocked,
                              physical_impact_scope=None, customer_closeout=duty["closeout"]),
                unchanged_delivery=dict(protected_on_time=panels[4]["protected"],
                                        via_fallback_observation=panels[4]["fallback"],
                                        ordinary_on_time=panels[4]["ordinary"], after_decision=execution["on_time"],
                                        host_batches=handoff["metering"]["host_batches"], net_steps=logical["net_units"]),
                logical=logical,
                dispatch_snapshot=dict(frame=dispatch["frame"], host_cpus=boundary["host_cpus"],
                                       ray_slots=boundary["ray_cpu_slots"], occupied=boundary["occupied_slots"],
                                       reserved=dispatch["protected_cpu_slots"], cpu_limit_milli=boundary["cpu_ceiling_milli"],
                                       memory_limit_bytes=boundary["memory_ceiling_bytes"],
                                       spare_slots=boundary["spare_cpu_slots"]),
                path_scope="同一宿主的一条临时内网路径。备用告警观测不构成第二条路径。客体消费工具参数，未挂载检查点。",
                path=path, lab_storage=shared_storage(admission, order),
                provider=dict(checks=provider["checks"], physical_release=close["device_review"]["physical_release"],
                              duration_ns=close["compute_review"]["provider_duration_ns"],
                              metered_bytes=close["network_review"]["metered_bytes"],
                              retained_bytes=close["volume_review"]["retained_bytes"],
                              due=provider["due"], zero_balance=provider["zero_balance"]),
                unbound=unbound)
