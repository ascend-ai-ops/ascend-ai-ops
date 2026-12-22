from dataclasses import replace
import unittest
from business_review import Policy, Request, Approval, review


class ScopeTest(unittest.TestCase):
    def setUp(self):
        self.request = Request("carrier", "assistant", "07792dd838f857a4b6e36bd29cb18ecd6bc203b1",
                               "pinned", "optimizer")
        self.policy = Policy(5, "clear", False, frozenset({"duty", "optimizer"}), 1, 0)
        self.ticket = Approval(self.request, 5, 100, "duty")

    def evaluate(self, **changes):
        policy = replace(self.policy, **changes)
        return review(self.request, [self.ticket], {("carrier", "assistant"): policy}, 99)

    def test_security_precedes_manual_and_performance(self):
        for state in ("stale", "investigating", "revoked", "unknown"):
            self.assertEqual(self.evaluate(security=state, manual=True), "security_hold")
        self.assertEqual(self.evaluate(manual=True), "manual")
        self.assertEqual(self.evaluate(epoch=6), "approval_hold")

    def test_scope_and_independence(self):
        policies = {("carrier", "assistant"):self.policy}
        for change in (dict(project="other"), dict(tenant="other"), dict(arm="feedback"),
                       dict(revision="new")):
            wrong = replace(self.ticket, request=replace(self.request, **change))
            self.assertEqual(review(self.request, [wrong], policies, 99), "approval_hold")
        for ticket in (replace(self.ticket, reviewer="optimizer"), replace(self.ticket, reviewer="other"),
                       replace(self.ticket, expires=99)):
            self.assertEqual(review(self.request, [ticket], policies, 99), "approval_hold")
        policies[("carrier", "other")] = replace(self.policy, security="revoked")
        other = replace(self.request, project="other")
        self.assertEqual(review(other, [], policies, 99), "security_hold")
        self.assertEqual(review(self.request, [], policies, 99), "approval_hold")

    def test_real_trial_is_not_release_authority(self):
        self.assertEqual(self.evaluate(training_min=120), "training_veto")
        self.assertEqual(self.evaluate(), "retain_baseline")
        stale = replace(self.request, revision="other")
        self.assertEqual(review(stale, [replace(self.ticket, request=stale)],
                                {("carrier", "assistant"):self.policy}, 99), "evidence_hold")
