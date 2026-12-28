"""Trace the audited, plan-only CPU candidate to the service that actually replied."""
from alarm_review import require
from planning_review import DEPLOY, identity
from pool_review import PERIOD


def manifest(plan):
    """Follow the pinned single-container Service -> Deployment -> Pod template."""
    deployment, = [obj for obj in plan["objects"] if obj["kind"] == "Deployment"]
    service, = [obj for obj in plan["objects"] if obj["kind"] == "Service"]
    spec = deployment["spec"]
    template = spec["template"]
    pod = template["spec"]
    container, = pod["containers"]
    port, = service["spec"]["ports"]
    backend, = container["ports"]
    probe = container["readinessProbe"]["httpGet"]
    labels = template["metadata"]["labels"]
    require(service["metadata"]["namespace"] == deployment["metadata"]["namespace"] == plan["namespace"]
            and service["metadata"]["name"] == plan["service"]
            and service["spec"]["selector"] == spec["selector"]["matchLabels"] == labels
            and port["targetPort"] == backend["containerPort"] == probe["port"],
            "candidate service does not reach the declared container")
    route = dict(namespace=plan["namespace"], service_type=service["spec"]["type"], port=port["port"],
                 deployment=deployment["metadata"]["name"], selector=labels, container=container["name"],
                 image=container["image"], target_port=port["targetPort"], readiness_path=probe["path"])
    volumes = {v["name"] for v in pod.get("volumes", [])}
    mounts = [m["name"] for m in container.get("volumeMounts", [])]
    require(set(mounts) <= volumes, "undeclared volume")
    return dict(replicas=spec["replicas"], container_resources=container["resources"],
                declared_route=route, node_selector=pod.get("nodeSelector", {}), volume_mounts=mounts)


def dependencies(site, order, declared):
    """Host counts cannot identify the backing device, network path or tenant volume."""
    contract = order["order"]["contract"]
    # read_site reports host aggregates. No physical relationship can be
    # recovered from a CPU label, a TCP port or the root block link.
    require(site["mapping"] == "unverified", "unsupported site mapping")
    compute = dict(training_device=contract["device"], cpu=order["state_audit"]["machine"]["cpu"],
                   training_leases_released=all(r[2] == "released" for r in order["leases"]),
                   unverified=["node_binding", "device_binding"])
    network = dict(host_interfaces_up=site["interfaces"].get("up", 0),
                   unverified=["network_element_path", "usable_link_gbps"])
    storage = dict(training_volume=contract["volume"], root_block_link=site["root_block_link"],
                   root_type=site["root_type"], unverified=["volume_binding", "mount_binding"])
    # An unverified training disk is not an implicit mount requirement
    # for a service whose manifest declares no data mounts.
    blockers = compute["unverified"] + network["unverified"]
    if declared["volume_mounts"]:
        blockers.extend(storage["unverified"])
    if not site["write_allowed"]:
        blockers.append("deployment_permission")
    return dict(deployment=site["mode"], blockers=blockers, apply=order["planning"]["apply"],
                compute=compute, network=network, storage=storage)


def retained_delivery(order, report, cutoff):
    """Attribute only new arrivals after compilation. Reuse the audited per-batch bills."""
    if "inference" not in report:
        return None
    usage = order["inference"]
    actor = order["owners"][0]
    rows = [r for r in order["api"] if cutoff <= r[2] < order["stop_ns"]]
    require(usage["scope"] == order["dispatch"]["scope"] and order["states"][-1]["service_alive"] is True
            and all(r[1] == actor and usage["bills"][r[0]][0] == r[0] for r in rows),
            "unbound post-plan usage")
    bills = [usage["bills"][r[0]] for r in rows]
    return dict(path=report["inference"]["scope"], actor=actor, batches=[r[0] for r in rows],
                commands=sum(r[7] for r in rows),
                on_time=sum(r[7] for r in rows if r[6]-r[2] <= PERIOD),
                input_tokens=sum(b[2] for b in bills), output_tokens=sum(b[3] for b in bills),
                max_latency_ns=max((r[6]-r[2] for r in rows), default=None),
                last_receipt_ns=max((r[6] for r in rows), default=None))


def review(site, order, report, frame):
    """Called only on the deploy branch of an independently verified order."""
    track = order["planning"]["track"]
    row, = [r for r in track if r["name"] == frame]
    contract = order["order"]["contract"]
    plan = row["plans"]["deploy"]
    digest = identity(plan)
    require(digest == DEPLOY and row["steady"] is True and row["policy"] == report["final_policy"]
            and plan["epoch"] == row["policy"][3] and plan["tenant"] == contract["tenant"]
            and report["order"] == contract["number"]
            and site["run"] == order["order"]["run"] == report["run"]
            and site["boot"] == order["state_audit"]["machine"]["boot"]
            and order["dispatch"]["scope"] == [plan["tenant"], report["order"], report["run"]]
            and order["planning"]["apply"] is False and report["applied"] == 0,
            "wrong deployment scope or execution state")
    snapshots = [r["name"] for r in track if identity(r["plans"]["snapshot_only"]) == digest]
    declared = manifest(plan)
    binding = dependencies(site, order, declared)
    feedback = retained_delivery(order, report, row["end"])
    if not feedback or not feedback["commands"]:
        continuity = "unverified"
    elif feedback["on_time"] < feedback["commands"]:
        continuity = "late"
    else:
        continuity = "on_time"
    return dict(at=row["name"], tenant=plan["tenant"], service=plan["service"], epoch=plan["epoch"],
                plan_sha256=digest, run=report["run"], order=report["order"], decided_ns=row["end"],
                same_digest_snapshot_only=snapshots, **declared, auto_apply=plan["auto_apply"],
                dependencies=binding, retained_service=continuity, retained_delivery=feedback)
