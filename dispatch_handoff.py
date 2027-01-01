"""Read-only scheduling review. Engine counterexamples never score a dispatch policy."""
from alarm_review import require
from proposal_replay import PIN, reviewed_order
from question_candidates import propose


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


def review(engine_holdout):
    constraint = engine_constraint(engine_holdout)
    selection, report, decision = reviewed_order()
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
