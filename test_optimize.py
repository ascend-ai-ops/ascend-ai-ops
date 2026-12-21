"""Replay the two example windows and independently mutate one input at a time."""

from dataclasses import replace
import unittest

from optimize import compare, demo, fingerprint, fixture


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.policy, self.rows, self.captures = fixture()
        self.base, self.other = self.rows[:2]

    def choose(self, *rows, policy=None, retained=None, now=1010):
        # Tests can create a fresh simulated capture or replay against the old one.
        if retained is None:
            retained = {r.stack.name: fingerprint(r) for r in rows}
        result = compare(policy or self.policy, rows, retained, now=now)
        self.assertIs(result["auto_promote"], False)
        self.assertNotIn("approved", result)
        return result

    def test_switch_uses_fresh_trace_and_shared_caps(self):
        data = demo()
        self.assertEqual(data["scope"], "synthetic-only")
        regular, peak = (t["result"] for t in data["trials"])
        for result, selection, score, gain in (
            (regular, "cohost", 4*97 + 46, 26),
            (peak, "replicas", 4*198 + 16, 22),
        ):
            self.assertEqual(result["decision"], "pending_review")
            self.assertIs(result["auto_promote"], False)
            self.assertEqual(result["proposed"], selection)
            self.assertEqual(result["ranked"][0]["score"], score)
            self.assertEqual(result["gain"], gain)
            self.assertEqual(result["excluded"]["sprint"], ["train_progress"])
            self.assertIn("pool_isolation", result["excluded"]["borrow"])
        self.assertIn("p95_limit", peak["excluded"]["cohost"])
        self.assertEqual(self.choose(*reversed(self.rows)), regular)

    def test_weight_change_and_local_tie_break(self):
        # A local speedup cannot displace the baseline on a global tie.
        fast = replace(self.other, online_good=97, train_done=20, tokens_s=999)
        self.assertEqual(self.choose(fast, self.base)["decision"], "keep_baseline")
        alt = replace(self.rows[2], online_good=97, train_done=25, tokens_s=620)
        best = replace(fast, train_done=25)
        self.assertEqual(self.choose(alt, best, self.base)["proposed"], "cohost")
        weighted = replace(self.policy, online_weight=40)
        self.assertEqual(self.choose(*self.rows, policy=weighted)["proposed"], "replicas")

    def test_never_promote_without_valid_baseline(self):
        self.assertEqual(self.choose()["reason"], "no_feasible_stack")
        strict = replace(self.policy, max_p95_ms=40)
        self.assertEqual(self.choose(*self.rows, policy=strict)["reason"], "no_feasible_stack")
        for rows in [(self.other,), (self.base, self.base, self.other),
                     (replace(self.base, quality_bp=9000), self.other)]:
            result = self.choose(*rows)
            self.assertEqual(result["reason"], "no_comparable_baseline")
            self.assertIsNone(result["proposed"])

    def test_incomparable_budget_or_workload(self):
        for change in [dict(trace="other"), dict(evaluation="v2"), dict(seconds=75),
                       dict(repeats=True), dict(repeats=2), dict(train_batches=70),
                       dict(slots=9), dict(cpus=20), dict(requests=120),
                       dict(budget_cents=101)]:
            with self.subTest(change=change):
                row = replace(self.other, window=replace(self.policy.window, **change))
                result = self.choose(self.base, row)
                self.assertEqual(result["excluded"]["cohost"], ["different_trial"])

    def test_detached_capture_rejects_changed_row(self):
        for changed in (replace(self.other, train_done=48),
                        replace(self.other, stack=self.base.stack),
                        replace(self.other, captured_at_s=1008)):
            name = changed.stack.name
            self.assertEqual(self.choose(changed, retained=self.captures)["excluded"][name],
                             ["capture_mismatch"])

    def test_authority_checks_entire_stack_not_label(self):
        for field, value in (("engine", "E9"), ("model", "M9"), ("device", "Z"),
                             ("tp", 2), ("pp", 1), ("topology", "direct"),
                             ("link_gbps", 400), ("container_cpus", 8),
                             ("residency", "resident"), ("shared_train_slots", 4)):
            with self.subTest(field=field):
                stack = replace(self.other.stack, **{field: value})
                result = self.choose(self.base, replace(self.other, stack=stack))
                self.assertIn("not_authorized", result["excluded"]["cohost"])

    def test_authorization_cannot_override_hard_limits(self):
        for change, reason in [(dict(rollback="missing"), "unverified_rollback"),
                               (dict(container_cpus=16), "cpu_budget"),
                               (dict(replicas=4), "slot_budget"),
                               (dict(shared_train_slots=0), "train_reserve"),
                               (dict(pp=1), "online_reserve"),
                               (dict(pool="dedicated"), "pool_isolation")]:
            with self.subTest(change=change):
                stack = replace(self.other.stack, **change)
                policy = replace(self.policy, allowed=(self.base.stack, stack))
                result = self.choose(self.base, replace(self.other, stack=stack), policy=policy)
                self.assertIn(reason, result["excluded"]["cohost"])

    def test_invalid_observations_never_rank(self):
        for change in [dict(online_good=101), dict(train_done=61), dict(cost_cents=101),
                       dict(quality_bp=9699), dict(p95_ms=151), dict(online_good=True),
                       dict(captured_at_s=1011), dict(captured_at_s=709),
                       dict(tokens_s=0), dict(tokens_s=-1)]:
            with self.subTest(change=change):
                result = self.choose(self.base, replace(self.other, **change))
                self.assertEqual(result["decision"], "keep_baseline")
                self.assertIn("cohost", result["excluded"])
        self.assertEqual(self.choose(*self.rows, now=1301)["decision"], "hold")
        self.assertEqual(self.choose(*self.rows, now=1300)["decision"], "pending_review")

    def test_malformed_policy_refused(self):
        for change in [dict(allowed=()), dict(allowed=(self.base.stack, self.base.stack)),
                       dict(max_age_s=True), dict(train_weight=-1), dict(restore_point="")]:
            with self.assertRaises(ValueError):
                self.choose(*self.rows, policy=replace(self.policy, **change))


if __name__ == "__main__":
    unittest.main()
