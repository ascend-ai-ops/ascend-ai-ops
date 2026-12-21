"""Independent replay checks for the Ray CPU batching review."""

from copy import deepcopy
import unittest

import control


class BatchingReview(unittest.TestCase):
    def setUp(self):
        self.base = control.read()
        self.item = control.read("examples/batching-candidate.json")
        self.facts = self.item["summary"]["batching"]

    def test_offline_overlay_only(self):
        original = deepcopy(self.base)
        lock = control.batching_candidate(self.base, self.item)
        self.assertFalse(control.plan(lock)["release"])
        self.assertEqual(self.base, original)
        self.assertEqual(sum(s[2] for s in self.facts["samples"][2:]), 40)
        self.assertEqual(self.item["summary"]["score"], None)
        self.assertNotIn("actor", self.facts)
        self.assertNotIn("node", self.facts)

    def test_reject_invalid_samples_and_decisions(self):
        for key, value in [("warmup_passes", 1), ("tool_calls", False),
                           ("requests_per_pass", 31), ("auto_promote", True),
                           ("decision", "accept"), ("samples", self.facts["samples"][:-1]),
                           ("samples", list(reversed(self.facts["samples"])))]:
            with self.subTest(field=key), self.assertRaises(ValueError):
                control.validate_batching(dict(self.facts, **{key: value}))
        for col, value in enumerate([16, 7, 12, True]):
            facts = deepcopy(self.facts)
            facts["samples"][2][col] = value
            with self.assertRaises(ValueError):
                control.validate_batching(facts)

    def test_report_has_to_match_manifest_and_actor(self):
        probe = dict(self.facts, actor="R", node="N", version=17,
                     checkpoint="checkpoint", workload="held")
        seq = dict(held_out=32, batching=probe, portfolio=dict(manifest=dict(
            producer="R", version=17, checkpoint="checkpoint", workload="held")))
        workers = [dict(role="rollout", actor="R", node="N")]
        self.assertEqual(control.batching_summary(seq, workers), self.facts)
        for key in ("actor", "node", "version", "checkpoint", "workload"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                control.batching_summary(dict(seq, batching=dict(probe, **{key: "other"})), workers)

    def test_keep_prior_telemetry_gate(self):
        self.item["summary"]["telemetry"]["stopped"] = False
        with self.assertRaises(ValueError):
            control.batching_candidate(self.base, self.item)
