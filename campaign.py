"""Pool-local admission for bounded engine trials. No production allocation API."""
from dataclasses import dataclass, replace
import json
from math import isfinite
from typing import Optional

from optimize import compare, fixture


@dataclass(frozen=True)
class Pool:
    """A partial observation can veto admission. Unknown inventory stays unknown."""
    at: int
    pool: Optional[str]
    chip: str
    topology: Optional[str]
    deployment: Optional[str]  # model, precision, engine build and layout revision
    workload: str    # task mix and SLA revision
    slots: int
    reserved: int    # includes serving, training, dedicated and failover capacity
    link_gbps: Optional[int]   # usable link capacity after production reservations
    lease_until: Optional[int]
    healthy: Optional[bool] = True
    authorized: Optional[bool] = True
    isolated: Optional[bool] = True


@dataclass(frozen=True)
class Trial:
    stable_s: int = 1800
    gap_s: int = 300
    run_s: int = 300
    drain_s: int = 60
    slots: int = 2
    min_link_gbps: int = 10
    tolerance_pct: int = 10

    def slot_deficit(self, observation):
        return max(0, self.slots - (observation.slots - observation.reserved))


def admit(history, now, trial, active=False):
    def result(mode, reason):
        return dict(mode=mode, reason=reason, slots=trial.slots if mode == "experiment" else 0,
                    drain=active and mode != "experiment", auto_promote=False)

    if (not all(type(x) is int and x > 0 for x in
                (trial.stable_s, trial.gap_s, trial.run_s, trial.drain_s, trial.slots,
                 trial.min_link_gbps, now))
            or type(trial.tolerance_pct) is not int or not 0 <= trial.tolerance_pct < 100):
        raise ValueError("invalid trial limits")
    if not history or not all(
            all(type(x) is int and x >= 0 for x in
                (s.at, s.slots, s.reserved, s.link_gbps, s.lease_until))
            and s.reserved <= s.slots and s.pool == history[-1].pool
            and all(isinstance(x, str) and x.strip() for x in
                    (s.chip, s.pool, s.topology, s.deployment, s.workload)) for s in history):
        return result("hold", "inventory")
    last = history[-1]
    if (not 0 <= now - last.at <= trial.gap_s
            or any(a.at >= b.at for a, b in zip(history, history[1:]))):
        return result("hold", "telemetry_clock")
    if last.healthy is not True or last.authorized is not True:
        return result("hold", "health_or_permission")
    if last.isolated is not True or trial.slot_deficit(last):
        return result("schedule", "protected_capacity")
    if last.lease_until - now < trial.run_s + trial.drain_s or last.link_gbps < trial.min_link_gbps:
        return result("schedule", "time_or_bandwidth")
    start = last.at
    low = high = last.link_gbps
    for s in reversed(history[:-1]):
        low, high = min(low, s.link_gbps), max(high, s.link_gbps)
        if (start - s.at > trial.gap_s or s.healthy is not True or s.isolated is not True
                or s.authorized is not True or s.lease_until < s.at or low < trial.min_link_gbps
                or (high - low) * 100 > low * trial.tolerance_pct
                or any(getattr(s, k) != getattr(last, k) for k in
                       ("chip", "topology", "deployment", "workload", "slots", "reserved"))):
            break
        start = s.at
        if last.at - start >= trial.stable_s:
            return result("experiment", "stable_spare_capacity")
    return result("schedule", "insufficient_stability")


def ceiling(flops_s, memory_Bps, link_gbps, flops, memory_bytes, link_bytes, measured, *, components_only=False):
    """Full overlap for a measured task, or isolated limits without a utilization claim."""
    def valid(x, allow_zero=False):
        return type(x) in (int, float) and isfinite(x) and (x >= 0 if allow_zero else x > 0)

    rates = {}
    for axis, capacity, work, scale in (("compute", flops_s, flops, 1), ("memory", memory_Bps, memory_bytes, 1),
                                        ("fabric", link_gbps, link_bytes, 1e9 / 8)):
        if any(not valid(x, axis == "fabric") for x in (capacity, work)
               if x is not None or not components_only):
            raise ValueError("invalid roof inputs")
        if work is None or capacity is None:
            rates[axis] = None
        elif work:
            rates[axis] = capacity * scale / work
    if components_only:
        if measured is not None:
            raise ValueError("partial limits cannot establish attainment")
        return rates
    if not valid(measured):
        raise ValueError("invalid measured rate")
    bound = min(rates.values())
    if measured > bound or not isfinite(bound):
        raise ValueError("inconsistent rates or units")
    return dict(units_s=bound, binding=min(rates, key=rates.get), fraction=measured / bound)


def demo(stable):
    policy, rows, captures = fixture(peak=not stable)
    base = policy.allowed[0]
    history = [Pool(i * 300, policy.pool, base.device, base.topology,
                    f"{base.model}/{base.engine}/tp{base.tp}/pp{base.pp}/r{base.replicas}",
                    policy.window.trace, policy.window.slots + 2, policy.window.slots,
                    100 if stable or i % 2 == 0 else 50, 3000) for i in range(7)]
    decision = admit(history, 1800, Trial())
    # In schedule mode retain the deployed model, engine and device.
    if decision["mode"] == "schedule":
        allowed = tuple(s for s in policy.allowed if
                        (s.device, s.model, s.engine, s.tp, s.pp, s.topology) ==
                        (base.device, base.model, base.engine, base.tp, base.pp, base.topology))
        policy = replace(policy, allowed=allowed)
        rows = [r for r in rows if r.stack in allowed]
    if decision["mode"] != "hold":
        decision["offline_review"] = compare(policy, rows, captures, now=1010)
    return decision


def targets(history, now, trial, task, profile):
    """Choose one family of controlled changes, never deploy them."""
    decision = admit(history, now, trial)
    if decision["mode"] == "hold":
        return decision
    if task not in ("decode", "prefill", "train"):
        raise ValueError("unsupported task")
    if decision["mode"] == "schedule":
        return dict(decision, actions=["queue_priority", "topology_affinity", "admission_limit"])
    pool = history[-1]
    roof = ceiling(link_gbps=pool.link_gbps, **profile)
    choices = {
        "compute": {"decode": "gemm_kernel", "prefill": "attention_kernel", "train": "fused_optimizer"},
        "memory": {"decode": "kv_layout", "prefill": "chunk_budget", "train": "activation_checkpoint"},
        "fabric": {"decode": "tp_placement", "prefill": "pipeline_partition", "train": "collective_bucket"},
    }
    return dict(decision, deployment=pool.deployment, chip=pool.chip, topology=pool.topology,
                task=task, roof=roof, actions=[choices[roof["binding"]][task]])


if __name__ == "__main__":
    print(json.dumps([demo(True), demo(False)], indent=2))
