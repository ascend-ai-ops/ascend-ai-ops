"""Read-only scheduling review. Engine counterexamples never score a dispatch policy."""
from alarm_review import require, same
from clock_review import DEADLINE, END
from paired_archives import STUDIES
from paired_rollback import review as review_paired
from proposal_replay import PIN, shared_review
from question_candidates import propose
from rollback_cross import ARMS
import withdrawal_evidence


def engine_constraint(holdout):
    """Keep request identities local to the original veto, including mixed windows."""
    windows = []
    for run, archive in holdout["runs"].items():
        for draw, sample in archive["draws"].items():
            for index, veto in enumerate(sample["vetoes"]):
                if "protected" not in veto["reasons"]:
                    continue
                late, unresolved = [], []
                for loss in veto["protected_losses"]:
                    bucket = late if loss["queue"]["residual_late_ns"] else unresolved
                    bucket.append(loss["request"])
                expected = "reject_gap_only" if late else "not_ruled_out_for_these_losses"
                require((late or unresolved) and veto["gap_review"] == expected, "inconsistent gap evidence")
                windows.append(dict(run=run, draw=draw, veto_index=index, method=veto["method"],
                                    case=veto["case"], model=veto["model"], engine=veto["engine"],
                                    gap_review=veto["gap_review"], still_late=late, not_ruled_out=unresolved))
    require(windows, "missing protected loss evidence")
    rejected = any(w["gap_review"] == "reject_gap_only" for w in windows)
    return dict(goal=holdout["goal"], scorer=holdout["scorer"], windows=windows,
                claim="eliminate_all_protected_losses_by_closing_gaps_only",
                decision="reject_gap_only" if rejected else "unproven")


def identity_conflicts(report):
    """Audit-only witnesses for the redacted protected-count question."""
    witnesses = []
    for draw, pairs in report["evidence"].items():
        for cell, row in pairs.items():
            before = set(row["S0"]["protected"])
            for method, vote in row["votes"].items():
                after = set(row[method]["protected"])
                if len(after) >= len(before) and before - after:
                    require("protected" in vote["veto"] and not vote["win"], "protected loss credited")
                    witnesses.append(dict(draw=draw, cell=cell, method=method, before=len(before), after=len(after),
                                          lost=sorted(before - after), gained=sorted(after - before),
                                          veto=vote["veto"]))
    return witnesses


def screen(selection, report):
    """Only sealed, independently measured policies can be considered for a repeat."""
    goal = selection["goal"]
    labels = sorted(report["evidence"])
    require(len(labels) == goal["draws"], "incomplete dispatch draws")
    proposals = selection["proposals"]
    baseline, = {p["parent"] for p in proposals.values()}
    development = {policy for p in proposals.values() for policy in p["scores"]}
    strategies, candidates = {}, []
    for method, result in report["strategies"].items():
        policy, draws = result["policy"], result["draws"]
        require(policy == proposals[method]["selection"] and sorted(draws) == labels, "unpaired policy")
        blocked = [label for label in labels if draws[label]["veto_windows"]
                   or draws[label]["wins"] < goal["required_wins_per_draw"]]
        if not blocked and result["decision"] == "repeat":
            candidates.append(policy)
        strategies[method] = dict(result, blocking_draws=blocked)
    tested = {s["policy"] for s in strategies.values()}
    return dict(run=selection["run"], revision=selection["rev"], source_sha256=PIN,
                goal=goal, scorer="dispatch_review.compare", development=selection["development"],
                budget_per_method={k: p["budget"] for k, p in proposals.items()},
                baseline=baseline, strategies=strategies,
                untested=sorted(development - tested), repeat_candidates=candidates,
                proposer=dict(decision=report["proposer"], paired_gain=dict(zip(labels, report["paired_gain"])),
                              scope="future_proposals_only"),
                identity_conflicts=identity_conflicts(report), questions=propose(report))


def _pending(engine_holdout, selection, report, decision):
    constraint = engine_constraint(engine_holdout)
    dispatch = screen(selection, report)
    next_review = None
    if (constraint["decision"] == "reject_gap_only" and not dispatch["repeat_candidates"]
            and all(s["decision"] == "restore-fifo" for s in dispatch["strategies"].values())):
        next_review = dict(action="verify_independent_withdrawal_receipt", run="51450360008-1",
                           expected_decision=decision)
    return dict(scope="archived_synthetic_cpu_only", read_only=True, engine_constraint=constraint,
                dispatch_holdout=dispatch, fallback_policy=dispatch["baseline"], next_review=next_review,
                rollback_executed=False, credit_to_order_review=False, full_cost_known=False, recursive_gain=None,
                experiment_allowed=False, promotion_allowed=False, live_authority=False, release=False)


def role_evidence(cells):
    """The audit has matched both ordered events and every subsequent dispatch to the trace."""
    roles = {}
    for role, other in (("policy", "method"), ("method", "policy")):
        events = [e for cell in cells.values() for e in cell["events"] if e["kind"] == role]
        roles[role] = dict(first=sum(c["first"] == role for c in cells.values()),
                           invalidated=sum(not e["valid"][role] for e in events),
                           other_preserved=sum(e["valid"][other] for e in events),
                           replay_refused=sum(e["replay"] == "refused" for e in events))
        if role == "policy":
            roles[role]["reselected"] = len(events)
    return roles


def _withdrawal(engine_holdout, bundle):
    """Consume the pending withdrawal using the same dispatch verdict as the independent audit."""
    audit, verified = withdrawal_evidence.replay(bundle, include_dispatch=True)
    handoff = _pending(engine_holdout, *verified)
    task = handoff["next_review"]
    source = handoff["dispatch_holdout"]
    require(task and task["action"] == "verify_independent_withdrawal_receipt"
            and task["run"] == bundle["key"] and task["expected_decision"]["source"] == source["source_sha256"]
            and same(task["expected_decision"], bundle["result"]["decision"])
            and audit["release"] is False, "unmatched withdrawal review")
    handoff["withdrawal_review"] = dict(
        **task, **audit, revision=bundle["sha"], archive_sha256=withdrawal_evidence.PIN, source_run=source["run"],
        status="verified_in_order", roles=role_evidence(audit["cells"]), reinstatement_allowed=False,
        deadline_ns=DEADLINE, window_end_ns=END, all_on_time=audit["late"] == 0,
        service_restored=False if audit["late_after_both"] else None, cause=None, preferred_order=None)

    # A missed deadline cannot revive either ticket. Only a paired review can follow.
    run, revision, pin, _ = STUDIES["cross"]
    handoff["next_review"] = dict(action="verify_paired_rollback", study="cross", run=run + "-1",
                                  revision=revision, archive_sha256=pin, arms=list(ARMS), read_only=True,
                                  withdrawal_run=task["run"], expected_decision=task["expected_decision"])
    return handoff


def review(engine_holdout, target):
    with shared_review():
        bundle = withdrawal_evidence.read()
        handoff = _withdrawal(engine_holdout, bundle)
        paired = review_paired(handoff["next_review"], handoff["withdrawal_review"], bundle["result"]["seed"])
    handoff["paired_review"] = paired
    handoff["next_review"] = dict(
        action="verify_order_standby_capacity", read_only=True, source_run=paired["run"], reason=paired["decision"],
        run=target["run"], revision=target["revision"], goal_sha256=target["goal_sha256"],
        manifest_sha256=target["manifest_sha256"], binding_sha256=target["binding_sha256"],
        checks=["resource_limits_and_reserves", "tenant_standby_capacity", "independent_authority"],
        use_experiment_thresholds=False)
    return handoff
