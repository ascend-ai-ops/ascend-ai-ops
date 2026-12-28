"""Reconcile checkpoint path decisions with one-use grants and receiver copies."""
from alarm_review import require, same
from domain_ops import affected
from journey_budget import Controller, Stop
from journey_review import ARCHIVE_RUN, ARCHIVE_REVISION, ARCHIVE_SHA256
from observability.paths import PATHS
from site_window import decide


def plan_frame(point, digest, paths):
    """Recompute from joint discovery and monitoring, without opening a connection."""
    inventory = point["inventory"]
    plan = decide(point["seq"], inventory, point["monitor"], digest, point["allowed"],
                  point["end"] - point["start"])
    require(same(plan, point["decision"]) and plan["experiment"] is False, "route replay differs")
    for side, service in inventory["services"].items():
        mount = service["mount"]
        identity = dict(volume=service["volume"], read_only=service["read_only"],
                        filesystem=mount["kind"], group=mount["group"])
        path = paths.setdefault(side, dict(**identity, missing_client_port_frames=[]))
        require(all(path[k] == val for k, val in identity.items())
                and service["read_only"] and mount["readonly"] and mount["matches"]
                and mount["object"] == digest, "different read-only mount or checkpoint")
        if side not in inventory["client"]["ports"]:
            path["missing_client_port_frames"].append(point["seq"])
    return plan


def grant_turnover(ledger, seq, previous, *, terminal=("cancel", "duplicate", "revoked")):
    """Order endpoint events only within the single-host archive and the same file."""
    marks = [(action, at) for n, action, at in ledger["trace"] if n == seq]
    require(marks and marks[0][0] == "reserve" and marks[-1][0] in terminal, "unresolved read grant")
    prior = None
    if previous:
        frame, mark, recorded = previous
        gap = marks[0][1] - recorded
        require(gap > 0, "new reservation before previous grant resolved")
        prior = dict(frame=frame, last_mark=mark, gap_to_reservation_ns=gap)
    return prior, (seq, *marks[-1])


def replay(data, reference):
    """The earlier archive has no authorization epochs or retry allowance."""
    require(reference["status"] == "verified_behavior_only" and reference["release"] is False
            and reference["source"] == dict(run=ARCHIVE_RUN, revision=ARCHIVE_REVISION, sha256=ARCHIVE_SHA256)
            and data["run"] == ARCHIVE_RUN and data["commit"] == ARCHIVE_REVISION and data["release"] is False,
            "unbound checkpoint delivery archive")
    flow = data["journey"]
    paths, windows, saved = {}, [], []
    previous = None
    for event in flow["attempts"]:
        index = len(saved)
        require(index < len(flow["lines"]), "attempt after complete delivery")
        line = flow["lines"][index]
        first, last = event["first"], event["last"]
        require(line["step"] == event["step"] and line["run"] == data["run"]
                and first["seq"] == 2 * len(windows) + 1 and last["seq"] == first["seq"] + 1
                and first["allowed"] is last["allowed"], "wrong file or permission window")
        initial = plan_frame(first, line["digest"], paths)
        final = plan_frame(last, line["digest"], paths)
        # A changed route cannot inherit the original endpoint's reservation.
        side = initial["route"]
        logs = flow["endpoints"][index]["logs"]
        ledger = logs[side] if side else dict(grants=[], trace=[])
        action, grant, _, observed = Controller.transfer_result(line, index, event, ledger, flow["prefix"])
        reply = event["reply"]
        window = dict(step=line["step"], initial_frame=first["seq"], recheck_frame=last["seq"],
                      initial=side, rechecked=final["route"], reason=final["reason"],
                      simulated_streams=final["streams"], armed=event["armed"], grant=grant,
                      client_status=reply["status"] if reply else None, observed_bytes=observed,
                      repeat_status=reply["repeat"] if reply else None, assessment=action)
        if grant:
            prior, previous = grant_turnover(ledger, first["seq"], previous)
            if prior:
                window["prior_grant"] = prior
        if action == "advance":
            saved.append(reply["orders"][index])
            previous = None
        windows.append(window)
    complete = sum(row["stored"]["size"] for row in saved)
    require(same(saved, flow["orders"]) and len(saved) == reference["published"]
            and complete == reference["received_bytes"], "route receipts differ from verified copies")
    # The hashed device group is scoped to this archive. Never compare it across hosts.
    groups = {}
    for side, path in paths.items():
        groups.setdefault(path.pop("group"), []).append(side)
    common = sorted(name for name in PATHS["east"] if len(affected(PATHS, name)) > 1)
    return dict(status="verified_behavior_only", source=reference["source"], paths=paths,
                filesystem_groups=list(groups.values()), shared_simulated_resources=common,
                redundancy="shared_filesystem" if len(groups) < len(paths) else "unverified",
                windows=windows, consumed_grants=sum(w["grant"] == "used" for w in windows),
                observed_bytes=sum(w["observed_bytes"] for w in windows),
                complete_copies=len(saved), complete_bytes=complete,
                retry_budget=None, release=data["release"])


def review(resources, data):
    retention = resources["checkpoint_retention"]
    target = retention["subject"]
    candidate, = resources["placement"]["candidates"]
    network = candidate["dependencies"]["network"]
    storage = candidate["dependencies"]["storage"]
    host = resources["host"]
    require(target["run"] == resources["source"]["run"] == candidate["run"]
            and target["boot"] == resources["source"]["boot"] and target["tenant"] == candidate["tenant"]
            and target["project"] == candidate["order"] and target["volume"] == storage["training_volume"]
            and target["checkpoint_sha256"] == resources["placement"]["training_return"]["checkpoint_sha256"]
            and retention["decision"] == "hold" and host["mapping"] == "unverified"
            and network["host_interfaces_up"] == host["interfaces"].get("up", 0)
            and "mount_binding" in storage["unverified"], "unbound order path or storage")
    # Interface counts do not identify a tenant path. A trial grant would not authorize a read.
    order = dict(run=target["run"], step=target["step"], volume=target["volume"],
                 host_interfaces_up=network["host_interfaces_up"],
                 missing=network["unverified"] + storage["unverified"] + ["checkpoint_read_grant"],
                 route=None, decision="hold")
    reference = retention["delivery_reference"]
    try:
        history = replay(data, reference)
    except (ValueError, Stop) as error:
        history = dict(status="unverified", source=reference["source"], reason=str(error))
        action = "verify_checkpoint_routes"
    else:
        needs_retry = any(w["assessment"] == "reissue" for w in history["windows"])
        action = "review_checkpoint_retry_budget" if needs_retry else "await_site_receipts"
    return dict(order=order, history=history, next_action=action)
