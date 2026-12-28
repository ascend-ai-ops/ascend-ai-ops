"""Read-only attribution after order_review and inflight_review verify the pinned drill."""
from alarm_review import require
from assistant_drill import matches_grant


def reconcile(order, policy):
    """Join on the tool's unique key, then verify version and the recorded receipt ID."""
    contract = order["contract"]
    scope = (contract["tenant"], contract["number"])
    version, enabled, mode, epoch, frozen = policy
    tickets, numbers = {}, set()
    for number, tenant, project, request, revision, asset in order["tickets"]:
        key = (tenant, project, request)
        require(type(number) is int and number > 0 and number not in numbers and key not in tickets,
                "ambiguous tool receipt")
        tickets[key] = (number, revision, asset)
        numbers.add(number)

    seen, confirmed, held = set(), [], []
    for tenant, project, request, revision, issued, status, receipt in order["intents"]:
        key = (tenant, project, request)
        require(key not in seen and type(issued) is int and issued > 0, "ambiguous tool intent")
        seen.add(key)
        ticket = tickets.get(key)
        # An earlier confirmed write remains evidence after revocation. It
        # confers no right to submit another copy under the restored version.
        if status == "confirmed":
            require(type(receipt) is int and ticket and ticket[:2] == (receipt, revision),
                    "receipt belongs to a different request or version")
            if key[:2] == scope:
                confirmed.append(dict(request=request, version=revision, epoch=issued,
                                      receipt=receipt, ticket_asset=ticket[2]))
            continue
        require(status in ("queued", "pending", "hold") and receipt is None and not ticket,
                "unreconciled tool write")
        if key[:2] != scope:
            continue
        other = [dict(project=p, receipt=row[0]) for (t, p, name), row in tickets.items()
                 if t == tenant and p != project and name == request]
        if not enabled or frozen or mode != "auto":
            reason = "project_stopped"
        elif not matches_grant(revision, issued, (version, mode, epoch)):
            reason = "superseded_epoch" if issued != epoch else "different_version"
        else:
            reason = "missing_receipt"
        held.append(dict(request=request, version=revision, epoch=issued, status=status,
                         receipt=None, excluded_other_projects=other, reason=reason,
                         action="manual_review", resend_allowed=False))
    require(tickets.keys() <= seen, "orphan tool receipt")
    return sorted(confirmed, key=lambda item: item["receipt"]), held


def review(data, report):
    """Decode the operation order recorded by OrderFlow for this archived scenario."""
    order, stop = data["order"], data["inflight"]
    scope = [order["contract"]["tenant"], order["contract"]["number"]]
    run = report["run"]
    events = {e["name"]: e for e in order["events"]}
    policy = report["final_policy"]
    require(order["run"] == stop["run"] == run and report["order"] == scope[1]
            and stop["scope"] == scope and stop["record"] == [[*scope, run, "reviewed"]]
            and all(e["scope"] == scope for e in order["events"])
            and policy == events["resumed"]["snapshot"] == events["rollback"]["snapshot"],
            "tool review outside the verified order")
    confirmed, held = reconcile(order, policy)
    # OrderFlow.manual attempts repair first, then looks up prior twice.
    repair, first_lookup, replay = events["rollback"]["results"]
    before = stop["prior"]
    gap = stop["projection"]["durable"] - stop["intake"]["durable"]
    require(gap > 0 and stop["stale_ticket"] == "denied" and stop["intake"]["status"] == "held",
            "independent stop did not block the old request")
    old, = [r for r in held if r["request"] == "repair"]
    before_matches = matches_grant(old["version"], old["epoch"], (before[0], before[2], before[3]))
    require(before_matches and old["reason"] == "superseded_epoch" and repair == "hold",
            "rollback renewed an old request")
    require([first_lookup, replay] == ["confirmed", "duplicate"]
            and sum(r["request"] == "prior" for r in confirmed) == 1,
            "lost reply was not reconciled exactly once")
    return dict(run=run, tenant=scope[0], project=scope[1], current_version=policy[0], current_epoch=policy[3],
                confirmed=confirmed, all_confirmed=not held,
                repair=dict(pre_projection_policy=before, before_projection=stop["stale_ticket"],
                            projection_gap_ns=gap,
                            frozen=events["frozen"]["results"][0],
                            telemetry_restored=events["telemetry_restored"]["results"][1],
                            rollback=repair),
                prior=dict(initial=events["open"]["results"][0], lookup=first_lookup, replay=replay),
                read_only=True), held
