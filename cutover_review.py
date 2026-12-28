"""Check a plan-only handover against client deadlines. Never send or replay traffic."""
from alarm_review import require
from canary_audit import check as check_canary
from gateway_audit import DIGESTS, RUN, check_gateway, receipt
from inference_receipt import batch_usage
from planning_review import ADOPT, DEPLOY, identity
from pool_review import PERIOD


def serving_history(revision, selector):
    """Reuse routing and drain evidence only. The kind clocks belong to another run."""
    source = dict(run=RUN, revision=revision, sha256={k: DIGESTS[k] for k in ("canary", "proxy")})
    try:
        canary, proxy = receipt("canary"), receipt("proxy")
        cases = check_canary(canary, revision)
        gateway = check_gateway(proxy, revision)
        require(all(r["primary"] == selector for r in canary["runs"]), "different stable selector")
    except (FileNotFoundError, ValueError) as error:
        reason = "missing" if isinstance(error, FileNotFoundError) else str(error)
        return dict(source=source, status="unverified", reason=reason)

    regression, = [r for r in canary["runs"] if r["case"] == "regression"]
    failure, = cases["regression"]["errors"]
    restored = [event[0] for event in regression["events"]
                if event[0] > failure and event[5] == selector["revision"]]
    cut = proxy["ledger"]["windows"][1][2]
    drain = [row for row in proxy["ledger"]["calls"] if row[0] == "drain"]
    pending, = [r for r in drain if r[6] < cut < r[7]]
    return dict(source=source, status="verified_behavior_only", cases=cases,
                first_stable_after_error=restored[0], stable_after_error=len(restored),
                stable_response=regression["check"], pending_at_takeover=pending[0]+"/"+pending[1],
                stable_during_drain=gateway["during_drain"],
                protected_on_stable_in_window=sum(r[4] for r in drain if r[5] == selector["revision"]),
                duplicates_rejected=gateway["rejected"], release=proxy["release"])


def command_windows(order, at, deadline):
    """Retain the original reply, even for work already queued or partly delivered."""
    windows = []
    for seq, actor, due, sent, _, _, done, _ in order["api"]:
        if done <= at:
            continue
        first, last = order["inference"]["events"][seq]
        require(first[0] == last[0] == actor == order["owners"][0] and first[4] <= last[4] == done,
                "cutover reply does not belong to the original actor")
        state = "new" if due >= at else ("queued" if sent > at else "in_flight")
        slack = due + deadline - done
        # A single pause starting at plan completion consumes no client budget
        # before arrival. Preserve the observed remaining path, with no retries.
        windows.append(dict(batch=seq, state=state, due_ns=due, received_ns=done,
                            deadline_ns=due+deadline, slack_ns=slack,
                            pause_limit_ns=max(0, due-at)+slack))
    return windows


def review(site, order, report, evidence, candidate, bounds):
    """Evaluate the original Ray service while the deployment remains a proposal."""
    row, = [r for r in order["planning"]["track"] if r["name"] == candidate["at"]]
    at, deadline = row["end"], bounds["deadline_ns"]
    retained = candidate["retained_delivery"]
    require(candidate["run"] == site["run"] == report["run"] == bounds["run"]
            and order["inference"]["scope"] == [candidate["tenant"], candidate["order"], candidate["run"]]
            and candidate["order"] == report["order"] and candidate["epoch"] == row["policy"][3]
            and identity(row["plans"]["deploy"]) == candidate["plan_sha256"] == DEPLOY
            and at == candidate["decided_ns"] and row["steady"] is True
            and order["planning"]["apply"] is False and report["applied"] == 0
            and bounds["model"] == report["inference"]["model"] and deadline == PERIOD,
            "unbound cutover plan, receipt or deadline")
    windows = command_windows(order, at, deadline)
    new = [w for w in windows if w["state"] == "new"]
    arrivals = [r for r in order["api"] if r[2] >= at]
    require(new and [w["batch"] for w in new] == retained["batches"]
            and retained["actor"] == order["owners"][0] and retained["last_receipt_ns"] == new[-1]["received_ns"]
            and all(retained[k] == v for k, v in batch_usage(order, arrivals).items()),
            "cutover does not reconcile with retained delivery")
    limiting = min(windows, key=lambda w: w["pause_limit_ns"])
    least = min(windows, key=lambda w: w["slack_ns"])
    require(least["slack_ns"] >= bounds["min_delivery_margin_ns"], "inconsistent client margin")

    # Alarm receipt time includes fallback and lookup. Do not infer protection
    # during a cut from alarms that were already settled before the plan.
    alarms = order["alarms"]
    require(len(alarms) == len(evidence["alarm_ns"]), "missing protected receipt")
    pending = sum(len(a[6]) for a, elapsed in zip(alarms, evidence["alarm_ns"])
                  if a[5]-elapsed < at < a[5])
    later = sum(len(a[6]) for a, elapsed in zip(alarms, evidence["alarm_ns"]) if a[5]-elapsed >= at)
    protected = dict(completed_before=sum(len(a[6]) for a in alarms if a[5] <= at),
                     pending=pending, new=later, last_receipt_ns=max(a[5] for a in alarms))
    rollback, = [e for e in order["order"]["events"] if e["name"] == "rollback"]
    require(rollback["at"] < at and rollback["snapshot"] == row["policy"], "different policy rollback")
    history = serving_history(site["sources"]["serving-source"], candidate["declared_route"]["selector"])
    if history["status"] == "unverified":
        action = "verify_serving_archive"
    elif identity(row["plans"]["adopt"]) == ADOPT:
        action = "review_existing_endpoint"
    else:
        action = "await_site_receipts"
    return dict(run=report["run"], plan_sha256=candidate["plan_sha256"], decided_ns=at,
                actor=retained["actor"], pending_batches=[w["batch"] for w in windows if w["state"] != "new"],
                windows=windows, protected=protected,
                first_arrival_after_ns=new[0]["due_ns"]-at,
                first_deadline_after_ns=min(w["deadline_ns"] for w in windows)-at,
                min_slack_ns=least["slack_ns"], min_slack_batch=least["batch"],
                ordinary_pause_if_path_unchanged_ns=limiting["pause_limit_ns"], limiting_batch=limiting["batch"],
                policy_rollback_ns=rollback["at"], serving_history=history,
                missing_receipts=["candidate_ready", "route_effective", "candidate_delivery", "independent_restore"],
                decision="retain_original", next_action=action)
