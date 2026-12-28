"""Trace the audited, plan-only CPU candidate to the service that actually replied."""
from alarm_review import require
from inference_receipt import batch_usage
from planning_review import DEPLOY, identity
from pool_review import RESOURCES, ready


def continuation(verified_steps, prepared):
    """Choose the next step from a verified ledger or reader-visible catalog prefix."""
    require(verified_steps and all(step == i for i, (step, _) in enumerate(verified_steps, 1))
            and len(verified_steps) in (prepared-1, prepared), "ambiguous interrupted progress")
    step, digest = verified_steps[-1]
    return dict(from_step=step, source_sha256=digest, next_step=step+1, prepared_committed=step == prepared)


def resume_point(lease, committed, prepared, *, returned):
    """Use only the outgoing writer's durable prefix, never its last RPC result."""
    owner, epoch, state = lease
    if not returned or state != "released" or not committed:
        return None
    require(all(row[1:3] == [owner, epoch] for row in committed), "different checkpoint writer")
    return continuation([(step, digest) for step, _, _, digest in committed], prepared)


def replacement_plan(order, row, admission, allowed, protected):
    """Replay the shared-pool decision using observations visible at this planning frame."""
    now = row["start"]
    old = order["leases"][0]
    observations = [s for s in order["states"] if s["owner"] == old[0] and s["at"] <= now]
    # pool_live closes the old lease after joint observation and before the moving dispatch.
    moving, = [c["due"] for c in order["primary_checks"] if c["phase"] == "moving"]
    if (not observations or not ready(observations[-1], old[0]) or not observations[-1]["service_alive"]
            or not observations[-1]["at"] < moving <= now or old[2] != "released"):
        return dict(action="wait_for_return")
    if not row["returning"] or row["free"][0] <= protected or row["free"][1:] != [1, 0]:
        return dict(action="hold")
    if not allowed or now < admission["auto_restored_ns"] or row["policy"][3] <= old[1]:
        return dict(action="reserve")
    prefix = [s for s in order["steps"] if s[1:3] == old[:2]]
    point = resume_point(old, prefix, order["inflight"]["attempt"]["step"], returned=True)
    if point is None:
        return dict(action="hold")
    return dict(action="resume", epoch=row["policy"][3], **point)


def training_return(order):
    """Locate the last trainer's return, not the identical free vector before reentry."""
    step, owner, epoch, digest = order["steps"][-1]
    commit = order["canary"][-1]
    active, exited = order["states"][-2:]
    track = {row["name"]: row for row in order["planning"]["track"]}
    resumed, released = track["resumed"], track["released"]
    lease, = [state for who, generation, state in order["leases"] if (who, generation) == (owner, epoch)]
    require((commit["step"], commit["owner"], commit["chosen"]) == (step, owner, digest)
            and lease == "released" and resumed["policy"][3] == released["policy"][3] == epoch,
            "unbound final training lease")
    require(active["owner"] == owner and active["alive"] is True and ready(exited, owner)
            and active["service_alive"] is exited["service_alive"] is True
            and active["peer_alive"] is exited["peer_alive"] is False
            and active["free"] == resumed["free"] and exited["free"] == released["free"],
            "unconfirmed trainer exit or changed service reservation")
    # pool_live.snapshot records a joint observation, not the exact exit time.
    # Ledger.close follows it and precedes LiveOrder.drained's 'released' sample.
    require(active["at"] < resumed["start"] < resumed["end"] < commit["begin"] < commit["committed_at"]
            < exited["at"] < released["start"] < released["end"], "training return out of order")
    delta = {key: after-before for key, before, after in zip(RESOURCES, active["free"], exited["free"])}
    require(delta == {"CPU": 1, "training": 1, "online": 0}, "wrong logical slot returned")
    return dict(step=step, owner=owner, epoch=epoch, checkpoint_sha256=digest, lease=lease,
                active_observed_ns=active["at"], commit_ack_ns=commit["committed_at"],
                exit_and_free_observed_ns=exited["at"], released_plan_start_ns=released["start"],
                commit_to_observation_ns=exited["at"]-commit["committed_at"],
                released_plan_end_ns=released["end"], free_before=active["free"],
                free_after=exited["free"], free_delta=delta)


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
    readiness = container["readinessProbe"]
    probe = readiness["httpGet"]
    labels = template["metadata"]["labels"]
    require(service["metadata"]["namespace"] == deployment["metadata"]["namespace"] == plan["namespace"]
            and service["metadata"]["name"] == plan["service"]
            and service["spec"]["selector"] == spec["selector"]["matchLabels"] == labels
            and port["targetPort"] == backend["containerPort"] == probe["port"],
            "candidate service does not reach the declared container")
    route = dict(namespace=plan["namespace"], service_type=service["spec"]["type"], port=port["port"],
                 deployment=deployment["metadata"]["name"], selector=labels, container=container["name"],
                 image=container["image"], target_port=port["targetPort"], readiness_path=probe["path"],
                 readiness_period_s=readiness["periodSeconds"],
                 termination_grace_s=pod["terminationGracePeriodSeconds"])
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
    actor = order["owners"][0]
    rows = [r for r in order["api"] if cutoff <= r[2] < order["stop_ns"]]
    require(order["states"][-1]["service_alive"] is True, "post-plan service unavailable")
    return dict(path=report["inference"]["scope"], actor=actor, batches=[r[0] for r in rows],
                **batch_usage(order, rows),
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
