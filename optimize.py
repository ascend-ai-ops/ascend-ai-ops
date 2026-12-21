"""Offline whole-stack comparison. The fixture is synthetic, not a benchmark.

The caller owns the policy and separately retained capture digests. A digest
detects a changed row, not the truth of a measurement or an actor's identity.
There is intentionally no approval or deployment interface here.
"""

from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
import json


@dataclass(frozen=True)
class Stack:
    name: str
    model: str
    device: str
    engine: str
    tp: int
    pp: int
    replicas: int
    topology: str
    link_gbps: int
    container_cpus: int
    residency: str
    shared_train_slots: int
    pool: str
    rollback: str


@dataclass(frozen=True)
class Window:
    # All candidates get identical input, evaluation and resource ceilings.
    trace: str
    evaluation: str
    requests: int
    train_batches: int
    seconds: int
    repeats: int
    slots: int
    cpus: int
    budget_cents: int


@dataclass(frozen=True)
class Policy:
    window: Window
    baseline: str
    allowed: tuple  # Exact authorized Stack objects, not candidate claims.
    pool: str
    restore_point: str
    min_online_slots: int = 2
    min_train_slots: int = 1
    min_train_done: int = 15
    min_quality_bp: int = 9700
    max_p95_ms: int = 150
    max_age_s: int = 300
    online_weight: int = 4
    train_weight: int = 1


@dataclass(frozen=True)
class Observation:
    # Counts cover the whole window. Rate and latency are supplied measurements.
    stack: Stack
    window: Window
    captured_at_s: int
    online_good: int  # correct responses returned within the service deadline
    train_done: int
    quality_bp: int
    p95_ms: int
    tokens_s: int
    cost_cents: int


def fingerprint(row):
    raw = json.dumps(asdict(row), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(raw.encode()).hexdigest()


def _positive(*values):
    return all(type(x) is int and x > 0 for x in values)


def _valid_stack(s):
    return (all(isinstance(x, str) and x.strip() for x in
                (s.name, s.model, s.device, s.engine, s.topology, s.pool, s.residency))
            and _positive(s.tp, s.pp, s.replicas, s.link_gbps, s.container_cpus)
            and type(s.shared_train_slots) is int and s.shared_train_slots >= 0)


def _validate(p, now):
    w = p.window
    if not (_positive(now, w.requests, w.train_batches, w.seconds, w.repeats,
                      w.slots, w.cpus, w.budget_cents, p.min_online_slots,
                      p.min_train_slots, p.min_train_done, p.min_quality_bp,
                      p.max_p95_ms, p.max_age_s, p.online_weight, p.train_weight)
            and w.trace and w.evaluation and p.pool and p.restore_point
            and p.min_quality_bp <= 10000 and p.min_train_done <= w.train_batches
            and all(_valid_stack(s) for s in p.allowed)
            and len({s.name for s in p.allowed}) == len(p.allowed)
            and p.baseline in {s.name for s in p.allowed}):
        raise ValueError("invalid comparison policy")


def _exclude(row, p, now, captures):
    w, s = p.window, row.stack
    if not _valid_stack(s) or not _positive(row.captured_at_s, row.p95_ms, row.tokens_s):
        return ["invalid_observation"]
    if not all(type(n) is int and 0 <= n <= cap for n, cap in
               ((row.online_good, w.requests), (row.train_done, w.train_batches),
                (row.quality_bp, 10000), (row.cost_cents, w.budget_cents))):
        return ["invalid_counts_or_over_budget"]
    if fingerprint(row) != captures.get(s.name):
        return ["capture_mismatch"]
    if (not all(_positive(x) for x in (row.window.requests, row.window.train_batches,
                                      row.window.seconds, row.window.repeats, row.window.slots,
                                      row.window.cpus, row.window.budget_cents))
            or row.window != w):
        return ["different_trial"]
    if not 0 <= now - row.captured_at_s <= p.max_age_s:
        return ["stale_or_future"]
    online = s.tp * s.pp * s.replicas
    checks = (
        (s in p.allowed, "not_authorized"),
        (s.pool == p.pool, "pool_isolation"),
        (s.rollback == p.restore_point, "unverified_rollback"),
        (online + s.shared_train_slots <= w.slots, "slot_budget"),
        (s.container_cpus <= w.cpus, "cpu_budget"),
        (online >= p.min_online_slots, "online_reserve"),
        (s.shared_train_slots >= p.min_train_slots, "train_reserve"),
        (row.quality_bp >= p.min_quality_bp, "quality_floor"),
        (row.p95_ms <= p.max_p95_ms, "p95_limit"),
        (row.train_done >= p.min_train_done, "train_progress"),
    )
    return [reason for passed, reason in checks if not passed]


def compare(policy, rows, captures, *, now):
    """Rank complete plans within one window; never compare scores across traces."""
    _validate(policy, now)
    rows = tuple(rows)
    p = policy
    names = Counter(r.stack.name for r in rows)
    rejected = {s.name: ["missing"] for s in p.allowed if s.name not in names}
    ranked = []
    for row in rows:
        name = row.stack.name
        reasons = ["duplicate"] if names[name] != 1 else _exclude(row, p, now, captures)
        if reasons:
            rejected[name] = reasons
            continue
        # Business value first. A local speedup cannot displace a tied baseline.
        score = p.online_weight * row.online_good + p.train_weight * row.train_done
        ranked.append(dict(name=name, score=score, tokens_s=row.tokens_s,
                           online_good=row.online_good, train_done=row.train_done,
                           cost_cents=row.cost_cents, p95_ms=row.p95_ms))
    ranked.sort(key=lambda x: (-x["score"], x["name"] != p.baseline,
                               -x["tokens_s"], x["cost_cents"], x["name"]))
    result = dict(window=p.window.trace, baseline=p.baseline, ranked=ranked,
                  excluded=rejected, decision="hold", proposed=None, auto_promote=False)
    if not ranked:
        return dict(result, reason="no_feasible_stack")
    if p.baseline in rejected:
        return dict(result, reason="no_comparable_baseline")
    leader = ranked[0]
    if leader["name"] == p.baseline:
        return dict(result, decision="keep_baseline", reason="no_strict_gain")
    base = next(r for r in ranked if r["name"] == p.baseline)
    return dict(result, decision="pending_review", reason="higher_global_value",
                proposed=leader["name"], gain=leader["score"] - base["score"])


def fixture(peak=False):
    """Illustrative options only. Device slots are logical CPU-test units."""
    def stack(name, model, device, engine, tp, pp, copies, link, gbps, cpus,
              residency, train, pool="shared"):
        return Stack(name, model, device, engine, tp, pp, copies, link, gbps, cpus,
                     residency, train, pool, "stable-v1")

    plans = (
        stack("baseline", "M1", "A", "E1", 2, 1, 2, "mesh", 100, 8, "warm", 4),
        stack("cohost", "M2", "B", "E2", 1, 2, 1, "switched", 200, 6, "elastic", 6),
        stack("replicas", "M1", "A", "E2", 2, 1, 3, "mesh", 100, 10, "resident", 2),
        stack("sprint", "M2", "B", "E1", 2, 1, 3, "switched", 200, 12, "resident", 2),
        stack("borrow", "M2", "B", "E2", 2, 1, 3, "switched", 200, 8, "warm", 2, "dedicated"),
    )
    window = Window("peak-v1" if peak else "normal-v1", "fixed-rubric-v1",
                    200 if peak else 100, 60, 60, 1, 8, 12, 100)
    policy = Policy(window, "baseline", plans[:-1], "shared", "stable-v1")
    # good requests, completed training batches, quality bp, P95 ms, tokens/s, cents
    normal = [(96, 24, 9830, 121, 510, 78), (97, 46, 9750, 133, 475, 72),
              (98, 19, 9830, 112, 620, 88), (100, 8, 9750, 76, 900, 95),
              (100, 58, 9750, 72, 880, 66)]
    busy = [(192, 18, 9830, 142, 585, 87), (176, 44, 9750, 193, 530, 82),
            (198, 16, 9830, 119, 730, 96), (200, 14, 9750, 80, 980, 99),
            (200, 56, 9750, 75, 950, 69)]
    rows = tuple(Observation(s, window, 1000, *metrics)
                 for s, metrics in zip(plans, busy if peak else normal))
    # Simulate separate capture at ingestion. Do not re-pin rows during comparison.
    captures = {r.stack.name: fingerprint(r) for r in rows}
    return policy, rows, captures


def demo():
    trials = []
    for peak in (False, True):
        p, rows, captures = fixture(peak)
        trials.append(dict(policy=asdict(p), observations=[asdict(r) for r in rows],
                           result=compare(p, rows, captures, now=1010)))
    return dict(scope="synthetic-only", objective="4 * online_good + train_done",
                trials=trials)


if __name__ == "__main__":
    print(json.dumps(demo(), indent=2))
