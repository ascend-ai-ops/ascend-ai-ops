"""Replay CPU schedule evidence without loading the child repository."""

import hashlib
import json


def require(condition, field):
    if not condition:
        raise ValueError(field)


def priority_replay(seq):
    """Reconstruct both queues from the declared independent scheduling fixture."""
    experiment = seq["priority"]
    plan = experiment["manifest"]
    original = seq["portfolio"]["manifest"]
    seed = "priority-20261220-v1"

    def signature(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    require(signature(plan) == experiment["manifest_digest"], "priority manifest")
    for key in ("producer", "executor", "version", "checkpoint", "workload", "harness"):
        require(plan[key] == original[key], "unbound priority trial")
    arms = ["retry_first", "protected_first"]
    require(plan["seed"] == seed and plan["schema"] == "cpu-priority/v1"
            and plan["policies"] == arms and plan["batch_size"] == 4
            and plan["retry_limit"] == 1 and plan["call_limit_per_window"] == 36
            and plan["timeout_ms"] == 10000 and plan["fault_timeout_ms"] == 10
            and plan["stop"] == "queue_empty_or_batch_limit"
            and plan["guard"] == "each_protected_group_and_each_window_total", "priority rules")
    require(len(experiment["windows"]) == len(plan["cases"]) == 8, "priority windows")
    keys = ("calls", "expired", "retried", "unattempted", "success", "unmet", "protected")
    totals = {arm: dict.fromkeys(keys, 0) for arm in arms}
    losses = []
    wins = 0
    for table, (case, window) in enumerate(zip(plan["cases"], experiment["windows"]), 1):
        def rank(label, n=8):
            return sorted(range(n), key=lambda i: signature([seed, table, label, i]))

        protected = rank("priority")[:2]
        a, b = rank("faults")[:2]
        faults = [[a, 1], [b, 1], [a, 2]]
        require(case == dict(dataset=table, protected=protected, faults=faults,
                             order=rank("arrivals", 32)), "priority case")
        require(set(window) == set(arms), "priority arms")
        outcomes = {}
        for arm in arms:
            priority = arm == "protected_first"
            initial = list(range(8))
            if priority:
                initial.sort(key=lambda g: g not in protected)
            queue = [[g, 1] for g in initial]
            done = [0] * 8
            cost = totals[arm]
            require(len(window[arm]) == 9, "priority budget")
            for group, attempt, success, elapsed, wait in window[arm]:
                require(all(type(x) is int for x in (group, attempt, success, elapsed))
                        and elapsed >= 0 and type(wait) is bool, "priority event")
                require(queue and queue.pop(0) == [group, attempt], "priority queue")
                expired = [group, attempt] in faults
                limit = 10_000_000 if expired else 10_000_000_000
                require((wait or elapsed >= limit) == expired, "priority timeout")
                require(success == (0 if expired else 4), "unexpected synthetic outcome")
                if expired and attempt == 1:
                    queue.insert(0 if not priority or group in protected else len(queue), [group, 2])
                done[group] += success
                cost["expired"] += 4 * expired
                cost["retried"] += 4 * (attempt == 2)
                cost["calls"] += 4
            cost["unattempted"] += 4 * sum(attempt == 1 for _, attempt in queue)
            cost["success"] += sum(done)
            cost["protected"] += sum(done[g] for g in protected)
            cost["unmet"] += 32 - sum(done)
            outcomes[arm] = done
        old, new = (outcomes[arm] for arm in arms)
        if sum(new) < sum(old) or any(new[g] < old[g] for g in protected):
            losses.append(table)
        wins += sum(new) > sum(old)
    decision = "reject" if losses else "retest"
    require(totals == experiment["totals"] and experiment["regressions"] == losses
            and experiment["recommendation"] == decision
            and experiment["strategy_score"] is None and experiment["auto_promote"] is False,
            "priority verdict")
    return {"manifest": experiment["manifest_digest"], "totals": totals, "wins": wins,
            "windows": 8, "losses": losses, "recommendation": decision}


def check_priority(facts):
    """Frozen expected verdict for this specific review fixture."""
    old = dict(calls=288, expired=96, retried=56, unattempted=24,
               success=192, unmet=64, protected=64)
    new = dict(calls=288, expired=80, retried=32, unattempted=0,
               success=208, unmet=48, protected=64)
    require(facts["totals"] == {"retry_first": old, "protected_first": new}
            and facts["windows"] == 8 and facts["wins"] == 4 and facts["losses"] == []
            and facts["recommendation"] == "retest", "review fixture changed")
