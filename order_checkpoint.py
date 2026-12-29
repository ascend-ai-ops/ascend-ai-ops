"""One synthetic order's final billed checkpoint. Shared issue-time and independent review rules."""
from hashlib import sha256
import json
import os
import re

from alarm_review import require, same
from checkpoint_peer import binding
from inference_receipt import digest
from inference_store import location
from lease_ledger import SCOPE
from site_path import MAX_OBJECT

ROLES = ("source", "recipient")
GRANT = "internal-step4-once"
TTL_NS = 5_000_000_000
PEER_MEMORY = 128 * 1024**2


def grant(site, locations):
    return dict(scope=[*SCOPE, site["run"]], revision=site["revision"], boot=site["boot"],
                purpose=GRANT, reads=1, max_bytes=MAX_OBJECT, lifetime_ns=TTL_NS,
                external=False, **locations)


def reserve(site, staging):
    """The runner owns both empty files. Only the source is visible to the original writer."""
    if (os.environ.get("OPS_CHECKPOINT_GRANT") != GRANT
            or os.environ.get("OPS_CHECKPOINT_MAX_BYTES") != str(MAX_OBJECT)):
        return False
    locations = {}
    for role in ROLES:
        path = staging / role / "receipt"
        path.parent.mkdir(mode=0o700)
        os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
        locations[role] = location(path, site["boot"])
    site["checkpoint_grant"] = grant(site, locations)
    return True


def timeline(order, clocks):
    """Only the original ledger interval. A later checkpoint fetch cannot lengthen it."""
    host = order["usage_delivery"]
    raw = {k: v for k, v in order.items() if k != "usage_delivery"}
    require(sha256(json.dumps(raw).encode()).hexdigest() == clocks["writer_sha256"],
            "writer readiness for another order")
    marks = dict(stop=order["stop_ns"], writer=order["inference"]["persistence"]["finished_ns"],
                 prepare_order=clocks["ready_ns"], writer_exit_and_wait=clocks["copy_start_ns"],
                 copy_order=clocks["copied_ns"], remove_sidecars=clocks["sidecars_removed_ns"],
                 remove_writer=clocks["removed_ns"], to_host_read=host["started_ns"], host_read=host["received_ns"])
    stamps = list(marks.values())
    require(all(type(t) is int and t > 0 for t in stamps) and all(a < b for a, b in zip(stamps, stamps[1:])),
            "incomplete post-window clock")
    return {name: end-start for name, start, end in zip(list(marks)[1:], stamps, stamps[1:])}


def target(site, order, clocks, report, result):
    """A verified service result is necessary but cannot authorize a network transfer by itself."""
    from order_evolution import freeze, strategy

    require(report["lab_accepted"] and result["metering_matched"]
            and result["dispatch"]["next_action"] == "retain_existing_service"
            and report["metering"]["storage"]["status"] == "received", "business hold")
    gates = strategy(report, result, freeze(report, result)["goal"])
    require(not gates["veto"] and not gates["unverified"], "service review veto")
    timeline(order, clocks)
    permission = site["checkpoint_grant"]
    locations = {k: permission[k] for k in ROLES}
    store = site["usage_store"]
    require(same(permission, grant(site, locations)) and permission["scope"] == store["scope"]
            and site["write_allowed"] is False, "no isolated grant")
    objects = [*locations.values(), store["location"]]
    require(all(set(obj) == {"directory", "file", "filesystem"}
                and all(re.fullmatch("[0-9a-f]{64}", v) for v in obj.values())
                and obj["filesystem"] == store["work_filesystem"] for obj in objects)
            and all(len({obj[k] for obj in objects}) == 3 for k in ("directory", "file")),
            "unrelated or shared bind")
    training = result["resources"]["training_review"]
    charge = training["charges"][-1]
    exported = order["state_audit"]["export"]
    require(training["net_units"] == charge["step"] == exported["step"] == 4
            and charge["units"] == 1 and charge["event"] == report["training_feedback"]["credited_events"][-1]
            and charge["owner"] == exported["owner"] and charge["epoch"] == exported["epoch"]
            and exported["lease"] == "released" and exported["sha256"] == charge["checkpoint_sha256"]
            and exported["location"] == permission["source"]
            and type(exported["bytes"]) is int and 0 < exported["bytes"] <= permission["max_bytes"]
            and order["inference"]["persistence"]["finished_ns"] < exported["stored_ns"] < clocks["ready_ns"],
            "unbilled or mismatched export")
    reference = order["state_audit"]["committed"][-1]["state"]["reference"]
    trajectory = report["training_feedback"]["trajectory"]
    require(all(trajectory[k] == charge[k] for k in ("step", "owner", "epoch", "event", "checkpoint_sha256"))
            and trajectory["output_model"] == reference["digest"]
            and trajectory["feedback_sha256"] == order["training_feedback"][-1]["sha256"],
            "checkpoint not bound to the reviewed trajectory")
    origin = dict(scope=permission["scope"], revision=site["revision"], charge=charge,
                  trajectory_sha256=trajectory["trajectory_sha256"],
                  model_version=reference["version"], model_sha256=reference["digest"],
                  admission_sha256=report["sha256"]["admission"], order_sha256=digest(order))
    return dict(grant=permission, origin=origin, clocks_sha256=digest(clocks),
                bytes=exported["bytes"], host_received_ns=order["usage_delivery"]["received_ns"],
                host_namespace=store["host_namespace"])


def decide(item, frame, now):
    """Both peers and both mounts must be live, fresh and scoped to this one object."""
    src, dst = (frame[k] for k in ROLES)
    size, checksum = item["bytes"], item["origin"]["charge"]["checkpoint_sha256"]
    expiry = frame["start_ns"] + TTL_NS
    network = frame["network"]
    checks = dict(
        permission=item["grant"]["purpose"] == GRANT and item["grant"]["reads"] == 1
                   and item["grant"]["external"] is False and 0 < size <= item["grant"]["max_bytes"] == MAX_OBJECT,
        network=network["internal"] is True and network["driver"] == "bridge"
                and network["peers"] == 2 and src["endpoint"] != dst["endpoint"]
                and len({src["namespace"], dst["namespace"], item["host_namespace"]}) == 3,
        binding=src["mount"]["group"] == dst["mount"]["group"]
                and src["mount"]["kind"] == dst["mount"]["kind"],
        source_object=src["sha256"] == checksum and src["bytes"] == size,
        room=dst["bytes"] == 0 and dst["sha256"] == sha256(b"").hexdigest()
             and dst["mount"]["available"] >= size and dst["mount"]["inodes"] > 0
             and frame["memory_available"] >= 2 * PEER_MEMORY and frame["cpus"] >= 1,
        freshness=item["host_received_ns"] < frame["start_ns"] < now <= expiry
                  and item["grant"]["lifetime_ns"] == TTL_NS)
    for role in ROLES:
        row = frame[role]
        mount, port = row["mount"], row["port"]
        checks[role] = (row["isolated"] is True and row["published"] is False
                        and row["memory_limit"] == PEER_MEMORY and row["nano_cpus"] == 500_000_000
                        and row["location"] == item["grant"][role] and mount["matches"] is True
                        and mount["readonly"] is row["docker_readonly"] is (role == "source")
                        and port["up"] is True and type(port["carrier"]) is int and port["carrier"] == 1
                        and type(port["mtu"]) is int and port["mtu"] >= 1280
                        and type(row["observed_ns"]) is int and frame["start_ns"] <= row["observed_ns"] <= now
                        and all(re.fullmatch("[a-f0-9]{64}", key) for key in
                                (row["namespace"], row["endpoint"], network["scope"], mount["group"])))
    denied = [name for name, good in checks.items() if not good]
    return dict(action="deny" if denied else "fetch_once", denied=denied, decided_ns=now, expires_ns=expiry,
                origin=item["origin"], target_sha256=digest(item), frame_sha256=digest(frame), bytes=size, sha256=checksum,
                source=binding(src), recipient=binding(dst))


def verify_transfer(item, log):
    frame = log["frame"]
    plan = decide(item, frame, log["decision"]["decided_ns"])
    require(same(plan, log["decision"]) and log["cleaned"] is True and "failure" not in log,
            "unauthorized or unfinished delivery")
    if plan["action"] == "deny":
        require(set(log) == {"clocks", "frame", "decision", "cleaned"}, "transfer after denial")
        return dict(reason="path_denied", blocked_by=plan["denied"], decision_sha256=digest(plan))
    require(set(log) == {"clocks", "frame", "decision", "sent", "received", "disk", "cleaned"},
            "incomplete or ambiguous delivery")
    sender, reader, disk = log["sent"], log["received"], log["disk"]
    for row, role in ((sender, "source"), (reader, "recipient")):
        require(row["decision_sha256"] == digest(plan) and row["endpoint"] == frame[role]["endpoint"]
                and row["origin_sha256"] == digest(item["origin"]),
                "receipt outside decision")
    require(all(row["bytes"] == plan["bytes"] and row["sha256"] == plan["sha256"]
                for row in (sender, reader, disk))
            and reader["location"] == disk["location"] == item["grant"]["recipient"]
            and disk["source_unchanged"] is True, "wrong persisted object")
    times = [plan["decided_ns"], reader["request_ns"], sender["sending_ns"], sender["sent_ns"],
             reader["received_ns"], reader["stored_ns"], disk["checked_ns"]]
    require(all(type(t) is int for t in times) and all(a < b for a, b in zip(times, times[1:]))
            and reader["stored_ns"] <= plan["expires_ns"], "handoff clock or permission expired")
    elapsed = reader["received_ns"] - reader["request_ns"]
    return dict(status="received", origin=item["origin"], decision_sha256=digest(plan),
                sent_bytes=sender["bytes"], received_bytes=reader["bytes"], payload_interval_ns=elapsed,
                application_Bps=reader["bytes"] * 10**9 // elapsed,
                after_usage_ns=disk["checked_ns"]-item["host_received_ns"])


def review(site, order, report, result, log):
    """Unusable checkpoint evidence must not erase a deadline failure or the original ledger."""
    outcome = dict(status="hold", automatic_retry=False, link_capacity_bps=None,
                   customer_tariff=None, release=False)
    try:
        clocks = log["clocks"]
        if report["metering"]["storage"]["status"] == "received":
            outcome["usage_stages_ns"] = timeline(order, clocks)
        item = target(site, order, clocks, report, result)
        outcome.update(verify_transfer(item, log))
    except (KeyError, ValueError, TypeError, IndexError):
        outcome["reason"] = "business_hold" if not report["lab_accepted"] else "unverified_checkpoint_delivery"
    return outcome
