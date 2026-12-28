"""Keep the serving actor available while evaluating a separate shared-slot trial."""
from collections import Counter

from alarm_review import require, same
from capacity_archive import replay
from capacity_evidence import summarize
from capacity_plan import ARMS, BATCH, LOADS, PRIORITY, RECOVERY, design
from capacity_search import DEVELOPMENT
from checkpoint_retention import subject
from inference_receipt import batch_usage
from lease_ledger import SCOPE


def online_during_transfer(order, resources):
    """Partition the already billed requests by observed changes of control."""
    target = subject(resources)
    relay = resources["training_relay"]
    local, standby, prior = relay["local"], relay["standby"], relay["order"]
    events = {e["name"]: e for e in order["order"]["events"]}
    takeover, rollback = events["takeover"], events["rollback"]
    actor = resources["training_service"]["actor"]
    moving = resources["fallback_dispatch"]["batches"]["moving"]
    require(same(target, resources["checkpoint_retention"]["subject"])
            and target["run"] == prior["run"] == order["order"]["run"]
            and target["boot"] == order["state_audit"]["machine"]["boot"]
            and target["step"] == prior["step"] and target["epoch"] == local["first_progress"]["epoch"]
            and takeover["scope"] == rollback["scope"] == [target["tenant"], target["project"]] == list(SCOPE)
            and relay["reference"]["status"] == "verified_two_host_cpu_replay"
            and len({target["run"].split("-")[0], relay["reference"]["source"]["run"], DEVELOPMENT[0]}) == 3
            and relay["reference"]["release"] is prior["issue_lease"] is prior["migrate"] is False
            and prior["decision"] == "hold" and "standby_authority" in prior["missing"],
            "unbound shared pool review")
    frames = standby["frames"]
    require(takeover["snapshot"] == frames["takeover"]["policy"]
            and rollback["snapshot"] == frames["rollback"]["policy"]
            and takeover["snapshot"][2] == "manual" and rollback["snapshot"][2] == "auto"
            and resources["placement"]["logical_capacity"]["online"] == 1
            and all(row["free"][2] == row["extra_slots"] == 0 for row in frames.values())
            and standby["max_extra_slots"] == 0 and not standby["additional_actor"]
            and actor == moving["actor"] == order["owners"][0], "changed service reservation")
    start, manual = local["stop_durable_ns"], takeover["at"]
    auto, end = rollback["at"], local["first_commit_ns"]
    require(start < manual < moving["arrival_ns"] < moving["received_ns"] < auto < end
            and auto == local["auto_restored_ns"] and end == order["canary"][0]["committed_at"]
            and not any(manual <= r["committed_at"] < auto for r in order["canary"]),
            "progress or dispatch outside control window")
    phases = {}
    for name, left, right in (("before_takeover", start, manual), ("manual", manual, auto),
                              ("after_rollback", auto, end)):
        rows = [r for r in order["api"] if left <= r[2] < right]
        phases[name] = batch_usage(order, rows)
        phases[name]["completed_in_phase"] = sum(r[7] for r in rows if r[6] <= right)
    arrivals = local["arrivals"]
    require(all(sum(phase[k] for phase in phases.values()) == arrivals[k]
                for k in ("commands", "on_time", "input_tokens", "output_tokens"))
            and arrivals["protected_requests"] == len(moving["request_ids"])
            and arrivals["protected_margin_ns"] == moving["margin_ns"],
            "relay traffic did not reconcile")
    serving = arrivals["protected_requests"] > 0 and arrivals["commands"] == arrivals["on_time"]
    keep = serving and moving["margin_ns"] >= 0
    return dict(run=target["run"], actor=actor, arrivals=phases, manual_bounds_ns=[manual, auto],
                protected_requests=len(moving["request_ids"]), protected_margin_ns=moving["margin_ns"],
                extra_slots=standby["max_extra_slots"], decision="retain_online" if keep else "hold", reserve=False,
                missing=["standby_authority", "priority_mapping", "recovery_deadline", "equivalent_serving_capacity"])


def missed_priority(data):
    """Compare the same planned request on all three arms, including time before admission."""
    misses = []
    counts = Counter()
    for site in ("a", "b"):
        raw = data[site]
        for case, window in zip(design(raw["seed"], site), raw["cases"]):
            rows = {r["arm"]: r for r in window["series"]}
            group = site + "/" + case["load"]
            for i in range(0, len(case["due"]), 16):
                offset = case["due"][i]
                elapsed = {a: r["calls"][i][3] - r["start"] - offset for a, r in rows.items()}
                for arm, latency in elapsed.items():
                    if latency <= PRIORITY:
                        continue
                    row = rows[arm]
                    due = row["start"] + offset
                    admitted = row["admissions"][i]
                    _, _, begin, finish, _ = row["calls"][i]
                    cut, released = row["marks"]["cut"], row["marks"]["released"]
                    # The interval covers the project change AND closing the old lease.
                    # It does not identify the lock owner or the cause of a delay.
                    overlap = cut <= due < released <= admitted
                    counts[group, arm] += 1
                    misses.append(dict(key=row["key"], group=group, batch=i, arm=arm,
                                       paired_latency_ns=elapsed, to_admission_ns=admitted-due,
                                       admission_to_start_ns=begin-admitted, execution_ns=finish-begin,
                                       control_interval_ns=released-cut,
                                       due_to_release_ns=released-due if overlap else None,
                                       late_at_admission=admitted-due > PRIORITY))
    require(all(counts[group, arm] == metrics["urgent_miss"]
                for group, rows in data["review"]["groups"].items() for arm, metrics in rows.items()),
            "unreconciled priority misses")
    return misses


def compare(data, machine):
    """Use the audited per-host vetoes. The demand arm is only the experimental control."""
    report = data["review"]
    groups = report["groups"]
    require(report["release"] is False and set(groups) == {s+"/"+load for s in ("a", "b") for load in LOADS}
            and all(set(rows) == set(ARMS) and len({(m["batches"], m["priority"]) for m in rows.values()}) == 1
                    for rows in groups.values()), "unpaired standby comparison")
    totals = summarize(data)
    sites = {site: dict(cpu=data[site]["host"]["cpu"], cpu_max=data[site]["cpu"],
                        same_cpu_label=data[site]["host"]["cpu"] == machine["cpu"],
                        same_boot=data[site]["host"]["boot"] == machine["boot"]) for site in ("a", "b")}
    manual = {}
    for arm in ARMS:
        count = Counter()
        for site in ("a", "b"):
            count.update(groups[site+"/manual"][arm])
        require(count["updates"] == count["recoveries"] == 0 and count["billed"] == 2*count["windows"]
                and count["screen_cpu_ns"] == totals[arm]["wasted_cpu_ns"], "manual takeover gained progress")
        manual[arm] = {k: count[k] for k in ("windows", "updates", "billed", "screen_cpu_ns", "idle_ns")}
    decisions = {}
    for arm in ARMS[1:]:
        vetoes = [dict(group=group, metric=metric, demand=groups[group]["demand"][metric],
                       proposed=groups[group][arm][metric]) for group, metric in report["losses"][arm]]
        decisions[arm] = dict(decision="reject" if vetoes else "needs_holdout", vetoes=vetoes)
    misses = missed_priority(data)
    during = [m for m in misses if m["due_to_release_ns"] is not None]
    timing = dict(during_control=len(during),
                  late_by_release=sum(m["due_to_release_ns"] > PRIORITY for m in during),
                  late_at_admission=sum(m["late_at_admission"] for m in misses),
                  manual_late_at_admission=sum(m["late_at_admission"] for m in during
                                               if m["group"].endswith("/manual")))
    return dict(status="verified_cpu_development_only", release=report["release"], sites=sites,
                limits_ns=dict(batch=BATCH, priority=PRIORITY, recovery=RECOVERY),
                control="demand", totals=totals, manual=manual, decisions=decisions,
                priority_timing=timing, priority_misses=misses)


def review(order, resources):
    current = online_during_transfer(order, resources)
    number, revision, digest = DEVELOPMENT
    reference = dict(source=dict(run=number, revision=revision, sha256=digest), release=False)
    try:
        reference.update(compare(replay(*DEVELOPMENT), order["state_audit"]["machine"]))
    except (FileNotFoundError, ValueError) as error:
        reference.update(status="unverified", reason="missing" if isinstance(error, FileNotFoundError) else str(error))
        action = "verify_shared_pool_archive"
    else:
        if current["decision"] == "hold":
            action = "review_service_continuity"
        elif reference["priority_timing"]["manual_late_at_admission"] and current["arrivals"]["manual"]["commands"]:
            action = "review_takeover_dispatch"
        else:
            action = "await_site_receipts"
    return dict(order=current, reference=reference, next_action=action)
