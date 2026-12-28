"""Reconcile route reservations with endpoint and client evidence, without fetching a file."""
from alarm_review import require, same
from checkpoint_routes import grant_turnover, plan_frame
from cut_review import fingerprint
from domain_ops import DEMAND, affected
from observability.paths import PATHS
from rewind_review import ORIGINAL
from site_window import bound_resources, compatible
from window_review import PIN, REV, RUN, verified_window


def pending_read(order, resources):
    """Identify the actual order receipt to request, independently of the lab archive."""
    prior = resources["meter_fork"]["order"]
    closeout = resources["resource_closeout"]
    bill = closeout["billing_review"]
    lookup, replica = bill["volume_lookup"], bill["replica_review"]
    candidate, = resources["placement"]["candidates"]
    network = candidate["dependencies"]["network"]
    run = prior["run"]
    event = replica["request_first"]
    target = lookup["local_events"][event]
    row = order["order"]["meter"][target["first"]-1]
    require(order["dispatch"]["scope"] == [lookup["tenant"], lookup["project"], run]
            and run == candidate["run"] == bill["run"] == replica["run"] == lookup["run"] == row["line"]["run"]
            and run.split("-")[0] not in (RUN, ORIGINAL[0])
            and event == row["line"]["event"] == lookup["request_first"] == bill["pending_events"][0]
            and fingerprint(row) == target["event_sha256"] and replica["independent_head"] is None
            and prior["host_interfaces_up"] == network["host_interfaces_up"]
            and prior["missing_path"] == network["unverified"] and prior["route"] is None
            and prior["decision"] == bill["decision"] == "hold" and closeout["status"] == "pending"
            and prior["recipient_net"] is bill["recipient_net"] is None
            and prior["resend_allowed"] is prior["promote_allowed"] is candidate["dependencies"]["apply"] is False
            and resources["read_only"] is True, "unbound meter read request")
    missing = list(network["unverified"])
    if "meter_volume_binding" in lookup["missing"]:
        missing.append("meter_volume_binding")
    if "billing" in closeout["missing_receipts"]:
        missing.extend(["meter_archive_identity", "meter_read_grant"])
    request = dict(tenant=lookup["tenant"], project=lookup["project"], run=run, event=event,
                   local_event_sha256=target["event_sha256"], plan_sha256=candidate["plan_sha256"],
                   missing=missing, decision=bill["decision"])
    return dict(**prior, read_allowed=False), request


def read_result(frame, servers, digest, size, initial, final):
    first, last = frame["first"], frame["last"]
    seq, route = first["seq"], initial["route"]
    armed = compatible(first, last)
    require(frame["armed"] is armed, "read eligibility changed")
    server = servers[route] if route else dict(grants=[], trace=[])
    grants = [g for g in server["grants"] if g[0] == seq]
    marks = [action for n, action, _ in server["trace"] if n == seq]
    require(len(grants) == int(bool(route)) and (not grants or grants[0][1] == digest),
            "unbound archive grant")
    state = grants[0][3] if grants else None
    replies = frame["replies"]
    received = [r for r in replies if r["status"] == 200]
    require(len(received) == marks.count("served") == int(state == "used")
            and all(r["bytes"] == size and r["object"] == digest for r in received)
            and all(not r["bytes"] for r in replies if r["status"] != 200),
            "archive transfer differs from receipt")
    if not armed:
        require(not received and (not route or state == "cancelled"), "unresolved reservation")
        if not first["allowed"] or not last["allowed"]:
            outcome = "manual_hold"
        elif final["route"]:
            outcome = "reserve_again"
        else:
            outcome = "await_" + final["reason"]
    elif state == "cancelled":
        require(marks == ["reserve", "arm", "cancel", "revoked"], "unconfirmed revocation")
        outcome = "endpoint_revoked"
    else:
        require(received and frame["kind"] == "dispatch", "missing client result")
        outcome = "received"
    return dict(frames=[seq, last["seq"]], initial=route, rechecked=final["route"],
                simulated_streams=final["streams"], armed=armed, grant=state, kind=frame["kind"],
                responses=sorted(r["status"] for r in replies), outcome=outcome,
                received_bytes=sum(r["bytes"] for r in received))


def replay(source):
    run, revision, digest = ORIGINAL
    data, audit = verified_window()
    size = source["archive_bytes"]
    require(source["source"] == dict(run=run, revision=revision, archive_sha256=digest)
            and source["status"] == "verified_isolated_cpu_replay" and source["release"] is False
            and source["transfer"]["main_unchanged"] and data["archive"] == digest
            and type(size) is int and size > 0 and audit["release"] is False, "different meter archive")
    paths, windows, limits = {}, {}, []
    cancelled_grant = None
    for frame in data["frames"]:
        first, last = frame["first"], frame["last"]
        initial = plan_frame(first, digest, paths)
        final = plan_frame(last, digest, paths)
        result = read_result(frame, data["servers"], digest, size, initial, final)
        windows[frame["case"]] = result
        if result["grant"]:
            ledger = data["servers"][initial["route"]]
            previous, terminal = grant_turnover(ledger, first["seq"], cancelled_grant,
                                                terminal=("served", "duplicate", "cancel", "revoked"))
            if previous:
                result["prior_grant"] = previous
            cancelled_grant = terminal if result["grant"] == "cancelled" else None
        if final["reason"] == "capacity":
            items = bound_resources(last["seq"], last["inventory"], last["monitor"])
            result["simulated_link_headroom_mbit_s"] = {
                name: r.free - r.reserve for name, r in items.items() if r.kind == "port" and r.healthy}
            for name, resource in items.items():
                if resource.healthy and resource.free - resource.reserve < DEMAND[resource.kind][1]:
                    limits.append(dict(frame=last["seq"], resource=name, unit=resource.unit,
                                       free=resource.free, reserve=resource.reserve, paths=affected(PATHS, name)))
    groups = {}
    for side, path in paths.items():
        groups.setdefault(path.pop("group"), []).append(side)
    reports = list(windows.values())
    received = [w for w in reports if w["outcome"] == "received"]
    cancelled = sum(w["grant"] == "cancelled" for w in reports)
    probes = sum(w["responses"].count(403) for w in reports if w["kind"] == "probe")
    revoked = sum(w["outcome"] == "endpoint_revoked" for w in reports)
    duplicates = sum(w["responses"].count(409) for w in reports)
    require(len(reports)*2 == audit["samples"] and len(groups) == audit["filesystem_groups"]
            and len(received) == audit["read_receipts"] and cancelled == audit["cancelled"]
            and probes + revoked == audit["denied"] and duplicates == audit["duplicates"],
            "inconsistent meter read totals")
    return dict(status="verified_isolated_cpu_replay", archive_run=run, archive_sha256=digest,
                archive_bytes=size, paths=paths, filesystem_groups=list(groups.values()),
                simulated_limits=limits, windows=windows, cancelled=cancelled, denied_probes=probes,
                revoked_after_arm=revoked, duplicate_denials=duplicates, complete_responses=len(received),
                received_bytes=sum(w["received_bytes"] for w in received), durable_copies=None)


def review(order, resources):
    current, request = pending_read(order, resources)
    reference = dict(source=dict(run=RUN, revision=REV, archive_sha256=PIN), release=False)
    try:
        reference.update(replay(resources["meter_fork"]["reference"]))
    except (FileNotFoundError, ValueError) as error:
        reference.update(status="unverified", reason="missing" if isinstance(error, FileNotFoundError) else str(error))
        action = "verify_meter_path_archive"
    else:
        if reference["complete_responses"] and reference["durable_copies"] is None:
            action = "review_meter_delivery"
        else:
            action = "await_site_receipts"
    return dict(order=current, reference=reference, next_action=action), request
