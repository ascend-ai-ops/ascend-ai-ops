"""Attribute a plan-only endpoint proposal without resolving a route or credentials."""
from urllib.parse import urlsplit

from alarm_review import require
from assistant_drill import matches_grant
from gateway_audit import DIGESTS, RUN
from inference_receipt import batch_usage
from planning_review import ADOPT, INITIAL, identity


def proposals(track, stop, candidate, final_policy):
    """A fresh observation of a plan does not create a fresh grant or a delivery."""
    versions, held = {}, {}
    current_version, _, current_mode, current_epoch, _ = final_policy
    current = current_version, current_mode, current_epoch
    for row in track:
        name, plan = row["name"], row["plans"]["adopt"]
        version, enabled, mode, epoch, frozen = row["policy"]
        reasons = []
        if stop["arrival"] <= row["end"] < stop["intake"]["durable"]:
            reasons.append("stop_pending")
        elif stop["intake"]["durable"] <= row["end"] < stop["reviewed"]:
            reasons.append("independent_stop")
        if frozen or not enabled:
            reasons.append("project_blocked")
        if mode != "auto":
            reasons.append("manual")
        if reasons:
            require(plan == "hold", "endpoint proposed during a stop or manual control")
            held[name] = reasons
            continue

        digest = identity(plan)
        expected = INITIAL if row["end"] < stop["intake"]["durable"] else ADOPT
        require(digest == expected and plan["epoch"] == epoch and plan["objects"] == []
                and plan["tenant"] == candidate["tenant"] and plan["service"] == candidate["service"]
                and plan["namespace"] == candidate["declared_route"]["namespace"],
                "wrong endpoint plan or epoch")
        if digest not in versions:
            versions[digest] = dict(plan_sha256=digest, version=version, epoch=epoch,
                                    first_plan_ns=row["end"], observations=[],
                                    matches_current_policy=matches_grant(version, epoch, current))
        versions[digest]["observations"].append(name)
    require(set(versions) == {INITIAL, ADOPT} and not versions[INITIAL]["matches_current_policy"]
            and versions[ADOPT]["matches_current_policy"], "obsolete endpoint plan or missing renewal")
    versions[INITIAL]["stop_confirmed_ns"] = stop["intake"]["durable"]
    return versions, held


def local_delivery(order, report, versions, cutover):
    """Reconcile existing bills by arrival, once per batch regardless of plan count."""
    stop = order["inflight"]
    usage = report["inference"]
    boundaries = [
        ("before_plan", order["window"][0]),
        ("initial_plan", versions[INITIAL]["first_plan_ns"]),
        ("stop_pending", stop["arrival"]),
        ("independent_hold", stop["intake"]["durable"]),
        ("project_hold", stop["projection"]["durable"]),
        ("await_fresh_plan", stop["reviewed"]),
        ("restored_plan", versions[ADOPT]["first_plan_ns"]),
        ("after_deploy_plan", cutover["decided_ns"]),
        ("end", order["stop_ns"]),
    ]
    windows = {}
    for (phase, start), (_, end) in zip(boundaries, boundaries[1:]):
        require(start < end, "endpoint event order")
        rows = [r for r in order["api"] if start <= r[2] < end]
        if phase == "after_deploy_plan":
            require([r[0] for r in rows] == [w["batch"] for w in cutover["windows"] if w["state"] == "new"],
                    "different cutover arrivals")
        windows[phase] = dict(start_ns=start, batches=len(rows), **batch_usage(order, rows))
    totals = {key: sum(w[key] for w in windows.values()) for key in
              ("batches", "commands", "input_tokens", "output_tokens")}
    require(usage["scope"] == "local-ray-client" and cutover["actor"] == order["owners"][0]
            and sum(w["on_time"] for w in windows.values()) == usage["on_time_commands"]
            and all(total == usage[key] for key, total in totals.items()), "unreconciled endpoint usage")
    return dict(scope=usage["scope"], actor=cutover["actor"], windows=windows, **totals)


def review(order, report, evidence, candidate, cutover):
    stop = order["inflight"]
    contract = order["order"]["contract"]
    scope = [contract["tenant"], contract["number"], order["order"]["run"]]
    track = order["planning"]["track"]
    first, last = track[0], track[-1]
    require(order["inference"]["scope"] == [*stop["scope"], stop["run"]] == scope
            and scope == [candidate["tenant"], report["order"], report["run"]]
            and stop["record"] == [[*scope, "reviewed"]] and stop["intake"]["status"] == "held"
            and stop["projection"]["status"] == "applied" and stop["stale_ticket"] == "denied"
            and stop["prior"] == first["policy"] and last["policy"] == report["final_policy"]
            and candidate["run"] == report["run"] == cutover["run"]
            and candidate["order"] == report["order"] and candidate["at"] == last["name"]
            and cutover["decided_ns"] == last["end"] == candidate["decided_ns"]
            and cutover["plan_sha256"] == candidate["plan_sha256"]
            and order["planning"]["apply"] is False and report["applied"] == 0,
            "unbound endpoint review or unexpected deployment")
    versions, held = proposals(track, stop, candidate, report["final_policy"])
    initial, latest = first["plans"]["adopt"], last["plans"]["adopt"]
    count = sum(len(v["observations"]) for v in versions.values())
    require(count == evidence["reuse_candidates"] and latest == dict(initial, epoch=candidate["epoch"])
            and identity(latest) == ADOPT, "inconsistent endpoint target or proposal count")
    # The pinned HTTPS fixture contains only a reference name. Never dereference it.
    route = urlsplit(latest["route"])
    require(route.scheme == "https" and route.hostname and route.hostname.endswith(".invalid")
            and "secret_ref" in latest,
            "unexpected endpoint fixture")
    delivery = local_delivery(order, report, versions, cutover)
    # A separate gateway archive can inform a settlement review, never this order's bill.
    history = cutover["serving_history"]
    source = history["source"]
    linked = (history["status"] == "verified_behavior_only" and source["run"] == RUN
              and source["sha256"].get("proxy") == DIGESTS["proxy"])
    return dict(tenant=scope[0], project=scope[1], run=scope[2], service=latest["service"],
                model_alias=latest["model"], route_kind="fixture_only", credential_reference_only=True,
                objects=len(latest["objects"]), auto_apply=latest["auto_apply"],
                proposals=count, plans=list(versions.values()), held=held, local_delivery=delivery,
                missing_receipts=["customer_endpoint_approval", "identity_and_data_scope", "quota_and_price",
                                  "provider_completion_and_usage"],
                external_billable_units=None, decision="hold", settlement_reference=RUN if linked else None,
                next_action="review_endpoint_settlement" if linked else "await_site_receipts")
