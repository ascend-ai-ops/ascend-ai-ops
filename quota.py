"""Reconstruct application quotas, dispatch order and peer waiting costs."""

import hashlib
import json


def require(condition, field):
    if not condition:
        raise ValueError(field)


def quota_replay(seq):
    def signature(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    data = seq["quota"]
    origin = seq["portfolio"]["manifest"]
    arms = ["burst", "alternate"]
    tenants = ["red", "blue"]
    plan = dict(schema="cpu-quota/v1", workload=origin["workload"], executor=origin["executor"],
                arms=arms, cases=[], dispatches=4, retry_per_tenant=1, group_size=4,
                guard="tenant_services_and_protected_no_loss_and_peak_gap_at_most_one")
    keys = ("calls", "expired", "retried", "unattempted", "success", "services",
            "protected", "bypasses", "peer_ns", "peak_gap")
    totals = {arm: {t: dict.fromkeys(keys, 0) for t in tenants} for arm in arms}
    losses = []
    require(len(data["windows"]) == 4, "quota windows")
    for table, window in enumerate(data["windows"], 18):
        def rank(label, count):
            return sorted(range(count), key=lambda i: signature(["paired-services-20261221-v1", table, label, i]))

        parts = rank("components", 8)
        pairs = [parts[i:i+2] for i in range(0, 8, 2)]
        slow = rank("delays", 8)[:table-16]
        faults = [[i, 1] for i in slow] + [[slow[0], 2]]
        plan["cases"].append(dict(dataset=table, services=pairs, protected=pairs[0],
                                  faults=faults, order=rank("rows", 32)))
        require(set(window) == set(arms), "quota arms")
        results = {}
        for arm in arms:
            trial = window[arm]
            require(len(trial["events"]) == 8, "quota dispatch count")
            results[arm] = {}
            for index, tenant in enumerate(tenants):
                owned = pairs[index::2]
                queue = [(g, 1) for g in sorted(owned[0] + owned[1])]
                cost = totals[arm][tenant]
                done = set()
                used = retries = gap = peak = 0
                for pos, (group, attempt, success, elapsed, wait) in enumerate(trial["events"]):
                    turn = (pos // 4 if arm == "burst" else pos % 2) ^ (table % 2)
                    require(all(type(n) is int for n in (group, attempt, success, elapsed))
                            and elapsed >= 0 and type(wait) is bool, "quota event")
                    if turn != index:
                        if used < 4:
                            gap += 1
                            peak = max(peak, gap)
                            cost["bypasses"] += 1
                            cost["peer_ns"] += elapsed
                        continue
                    gap = 0
                    take = 0
                    for pair in owned:
                        needed = set(pair) - done
                        if needed and len(needed) <= 4 - used and needed <= {g for g, _ in queue}:
                            take = next(i for i, item in enumerate(queue) if item[0] in needed)
                            break
                    require(queue and queue.pop(take) == (group, attempt), "tenant quota queue")
                    late = [group, attempt] in faults
                    require((wait or elapsed >= (10_000_000 if late else 10_000_000_000)) == late
                            and success == (0 if late else 4), "quota completion")
                    used += 1
                    retries += int(attempt == 2)
                    cost["expired"] += 4 * late
                    if not late:
                        done.add(group)
                    elif attempt == 1 and not retries and not any(a == 2 for _, a in queue):
                        queue.insert(0, (group, 2))
                require(used == trial["used"][tenant] == 4 and retries == trial["retries"][tenant] <= 1,
                        "actor quota disagreement")
                flags = [int(set(p) <= done) for p in owned]
                results[arm][tenant] = [sum(flags), flags[0], peak]
                cost["calls"] += used * 4
                cost["retried"] += retries * 4
                cost["unattempted"] += sum(a == 1 for _, a in queue) * 4
                cost["success"] += len(done) * 4
                cost["services"] += sum(flags)
                cost["protected"] += flags[0]
                cost["peak_gap"] = max(cost["peak_gap"], peak)
        for tenant in tenants:
            base, test = (results[a][tenant] for a in arms)
            if test[0] < base[0] or test[1] < base[1] or test[2] > 1:
                losses.append([table, tenant])
    require(signature(plan) == signature(data["manifest"]) == data["manifest_digest"], "quota plan")
    require(signature(totals) == signature(data["totals"]) and data["losses"] == losses
            and data["recommendation"] == ("reject" if losses else "retest")
            and data["strategy_score"] is None and data["auto_promote"] is False, "quota results")
    return dict(manifest=data["manifest_digest"], totals=totals, losses=losses,
                recommendation=data["recommendation"])


def check_quota(facts):
    require(facts["losses"] == [] and facts["recommendation"] == "retest", "quota gate")
    require(set(facts["totals"]) == {"burst", "alternate"}, "quota comparisons")
    for arm, tenants in facts["totals"].items():
        require(set(tenants) == {"red", "blue"}, "quota tenants")
        for tenant, cost in tenants.items():
            red = tenant == "red"
            expected = dict(calls=64, expired=32 if red else 20, retried=12 if red else 16,
                            unattempted=12 if red else 16, success=32 if red else 44,
                            services=3 if red else 4, protected=3 if red else 4,
                            peak_gap=4 if arm == "burst" else 1,
                            bypasses=8 if arm == "burst" else 14)
            require(all(type(v) is int and v >= 0 for v in cost.values())
                    and cost["peer_ns"] > 0
                    and {k: v for k, v in cost.items() if k != "peer_ns"} == expected,
                    "quota metrics")


def verify_sandbox(seq):
    trial = seq["quota"]
    data = seq["sandbox"]
    require(data["schema"] == "cpu-process/v1" and data["backend"] == "local-process"
            and type(data["active"]) is int and data["active"] == 0, "sandbox scope")
    expected = []
    for case, window in zip(trial["manifest"]["cases"], trial["windows"]):
        table = case["dataset"]
        arms = ["burst", "alternate"] if table % 2 == 0 else ["alternate", "burst"]
        for arm in arms:
            charged = dict(red=0, blue=0)
            for group, attempt, success, elapsed, wait in window[arm]["events"]:
                pair, = [i for i, p in enumerate(case["services"]) if group in p]
                tenant = ("red", "blue")[pair % 2]
                task = f"holdout-{table}/{arm}/{tenant}/{group}"
                charged[tenant] += 1
                late = [group, attempt] in case["faults"]
                if late:
                    require(success == 0 and elapsed >= 100_000_000, "interrupted lease credited")
                expected.append([len(expected) + 1, task, attempt, charged[tenant],
                                 -15 if late else 0, 4, "reclaimed"])
            require(charged == window[arm]["used"], "sandbox debit mismatch")
    require(len(expected) == 64 and json.dumps(data["leases"]) == json.dumps(expected),
            "sandbox lifecycle")
    return dict(schema=data["schema"], backend=data["backend"], reclaimed=len(expected),
                interrupted=sum(row[4] == -15 for row in expected),
                charged_calls=sum(row[5] for row in expected),
                retry_leases=sum(row[2] == 2 for row in expected), active=data["active"])


def verify_telemetry(seq):
    observed = seq["telemetry"]
    pairs = [[a, t] for a in ("burst", "alternate") for t in ("red", "blue")]
    fields = ["charged_commands", "retry_commands", "reclaimed_leases", "interrupted_leases"]
    require(observed["schema"] == "cpu-prometheus/v1" and observed["scope"] == "worker-loopback"
            and observed["pairs"] == pairs and observed["counters"] == fields
            and observed["stopped"] is True and type(observed["errors"]) is int
            and observed["errors"] == 0, "unverified telemetry scope")
    frames = observed["frames"]
    leases = seq["sandbox"]["leases"]
    require(len(frames) == 17 and len(leases) == 64, "missing scrape")
    last = 0
    for index, (elapsed, active, rows) in enumerate(frames):
        require(type(elapsed) is int and elapsed > last, "stale scrape")
        last = elapsed
        # Recompute every prefix. An in-flight lease has a debit but no exit yet.
        finished = (index // 2) * 8
        expected = [[0, 0, 0, 0] for _ in pairs]
        for offset, lease in enumerate(leases[:finished + index % 2]):
            _, task, attempt, _, code, calls, _ = lease
            row = expected[pairs.index(task.split("/")[1:3])]
            row[0] += calls
            row[1] += calls * (attempt == 2)
            if offset < finished:
                row[2] += 1
                row[3] += code != 0
        require(type(active) is int and active == index % 2
                and json.dumps(rows) == json.dumps(expected), "contradictory scrape")
    return dict(schema=observed["schema"], scope=observed["scope"], samples=len(frames),
                active_samples=sum(f[1] for f in frames), stopped=True, errors=0,
                final=[sum(metric) for metric in zip(*frames[-1][2])])
