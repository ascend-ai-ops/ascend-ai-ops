"""Independent replay of paired service schedules on synthetic tool tables."""

import hashlib
import json


def require(condition, field):
    if not condition:
        raise ValueError(field)


def service_replay(seq, dependency=False):
    def signature(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    data = seq["dependencies" if dependency else "services"]
    source = seq["portfolio"]["manifest"]
    seed = "paired-services-20261221-v1"
    arms = ["retry_first", "dependency_first" if dependency else "protected_first"]
    expected = {k: source[k] for k in ("producer", "executor", "workload", "harness", "version", "checkpoint")}
    expected.update(schema="cpu-dependency/v1" if dependency else "cpu-service/v1", seed=seed, policies=arms, call_limit=36,
                    retry_limit=1, timeout_ms=10000, fault_timeout_ms=10, cases=[],
                    stop="queue_empty_or_batch_limit", guard="first_pair_and_total_per_window")
    keys = ("calls", "expired", "retried", "unattempted", "success", "unmet",
            "services", "protected_services", "incomplete")
    totals = {k: dict.fromkeys(keys, 0) for k in arms}
    losses, counts = [], []
    require(len(data["windows"]) == (5 if dependency else 4), "service windows")
    known_costs = {}
    for table, window in enumerate(data["windows"], 13 if dependency else 10):
        def rank(name, n):
            return sorted(range(n), key=lambda i: signature([seed, table, name, i]))

        groups = rank("components", 8)
        pairs = [groups[i:i + 2] for i in range(0, 8, 2)]
        slow = rank("delays", 8)[:2 + (table - 10) % 4]
        faults = [[i, 1] for i in slow] + [[slow[0], 2]]
        expected["cases"].append(dict(dataset=table, services=pairs, protected=pairs[0],
                                      faults=faults, order=rank("rows", 32)))
        require(set(window) == set(arms), "service policies")
        completed = []
        for name in arms:
            priority = name == "protected_first"
            queue = [(i, 1) for i in sorted(range(8), key=lambda g: priority and g not in pairs[0])]
            done = set()
            cost = totals[name]
            require(len(window[name]) == 9, "service budget")
            for step, (group, attempt, success, elapsed, wait) in enumerate(window[name]):
                require(all(type(v) is int for v in (group, attempt, success, elapsed))
                        and type(wait) is bool and elapsed >= 0, "service event")
                index = 0
                if name == "dependency_first":
                    eligible = []
                    for position, (component, _) in enumerate(queue):
                        pair, = [p for p in pairs if component in p]
                        pending = [p for p in pair if p not in done]
                        if (len(pending) <= 9 - step
                                and all(any(g == p for g, _ in queue) for p in pending)):
                            eligible.append((pair != pairs[0], position))
                    if eligible:
                        index = min(eligible)[1]
                require(queue and queue.pop(index) == (group, attempt), "service queue")
                expired = [group, attempt] in faults
                require((wait or elapsed >= (10_000_000 if expired else 10_000_000_000)) == expired
                        and success == (0 if expired else 4), "service completion")
                cost["calls"] += 4
                cost["retried"] += 4 * (attempt == 2)
                cost["expired"] += 4 * expired
                cost["success"] += success
                if not expired:
                    done.add(group)
                elif attempt == 1:
                    pos = 0 if not priority or group in pairs[0] else len(queue)
                    queue.insert(pos, (group, 2))
            cost["unattempted"] += 4 * sum(a == 1 for _, a in queue)
            cost["unmet"] += 32 - 4 * len(done)
            results = [int(a in done and b in done) for a, b in pairs]
            cost["services"] += sum(results)
            cost["incomplete"] += 4 - sum(results)
            cost["protected_services"] += results[0]
            completed.append([sum(results), results[0]])
            if dependency and table == 13:
                known_costs[name] = cost.copy()
        counts.append(completed)
        if any(n < o for n, o in zip(completed[1], completed[0])):
            losses.append(table)
    require(signature(expected) == signature(data["manifest"]) == data["manifest_digest"], "service rules")
    require(signature(totals) == signature(data["totals"]) and data["regressions"] == losses
            and data["recommendation"] == ("reject" if losses else "retest")
            and data["strategy_score"] is None and data["auto_promote"] is False, "service verdict")
    result = dict(totals=totals, regressions=losses, counts=counts, recommendation=data["recommendation"],
                  manifest=data["manifest_digest"])
    if dependency:
        result["fresh"] = {name: {k: totals[name][k] - known_costs[name][k] for k in keys}
                           for name in arms}
    return result


def check_services(facts):
    baseline = dict(calls=144, expired=64, retried=44, unattempted=28, success=80,
                    unmet=48, services=6, protected_services=2, incomplete=10)
    candidate = dict(calls=144, expired=60, retried=20, unattempted=4, success=84,
                     unmet=44, services=7, protected_services=3, incomplete=9)
    require(facts["totals"] == dict(retry_first=baseline, protected_first=candidate),
            "service costs")
    expected = [[[2, 1], [3, 1]], [[2, 1], [2, 1]], [[0, 0], [2, 1]], [[2, 0], [0, 0]]]
    require(json.dumps(facts["counts"]) == json.dumps(expected)
            and facts["regressions"] == [13] and facts["recommendation"] == "reject",
            "service regression must remain rejected")


def check_dependencies(facts):
    expected = [[[2, 0], [2, 0]], [[2, 1], [2, 1]], [[2, 0], [3, 1]],
                [[1, 1], [1, 1]], [[0, 0], [1, 0]]]
    require(json.dumps(facts["counts"]) == json.dumps(expected)
            and facts["regressions"] == [] and facts["recommendation"] == "retest",
            "dependency guard")
    keys = ("calls", "expired", "retried", "unattempted", "success", "unmet",
            "services", "protected_services", "incomplete")
    old = [144, 64, 40, 24, 80, 48, 5, 2, 11]
    new = [144, 60, 44, 28, 84, 44, 7, 3, 9]
    known = [36, 16, 12, 8, 20, 12, 2, 0, 2]
    for section in ("fresh", "totals"):
        expected_costs = {}
        for policy, costs in (("retry_first", old), ("dependency_first", new)):
            values = costs if section == "fresh" else [a + b for a, b in zip(costs, known)]
            expected_costs[policy] = dict(zip(keys, values))
        require(facts[section] == expected_costs, "dependency accounting")
