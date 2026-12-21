"""Check peer observations without using a live cluster or storing identifiers."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import control
import peer_review


class PeerReview(unittest.TestCase):
    def setUp(self):
        self.workers = [dict(actor="l", role="learner", node="h", container="one"),
                        dict(actor="r", role="rollout", node="w", container="two")]
        local = [[i+1, i % 2, [[i, 0, i, 0]]*4] for i in range(17)]
        frames = [[j+1] + ([None, None] if i is None else deepcopy(local[i][1:]))
                  for j, i in enumerate([0, 2, 4, 6, 8, None, 8, 8, 10, 12, 14, 16, None])]
        self.data = dict(schema="cpu-peer-monitor/v1", scope="head-to-worker",
                         observer="h", node="w", actor="a", frames=frames,
                         decisions=["allow"]*5 + ["hold"]*2 + ["allow"]*5 + ["hold"],
                         windows=8, stopped=True)
        self.seq = dict(telemetry=dict(frames=local), harness=dict(node="w", actor="a"),
                        peer_monitor=self.data)

    def summarize(self, **changes):
        with patch.object(peer_review, "verify_telemetry") as check:
            facts = peer_review.summarize(dict(self.seq, peer_monitor=dict(self.data, **changes)), self.workers)
            check.assert_called_once()
            return facts

    def test_local_ledger_required(self):
        with patch.object(peer_review, "verify_telemetry", side_effect=ValueError("ledger")):
            with self.assertRaisesRegex(ValueError, "ledger"):
                peer_review.summarize(self.seq, self.workers)

    def test_boundaries(self):
        self.assertEqual(self.summarize()["holds"], 3)
        for changes in (dict(actor="z"), dict(observer="w"), dict(node="h"), dict(stopped=1),
                        dict(windows=8.0), dict(scope="loopback"), dict(extra=True)):
            with self.subTest(change=changes), self.assertRaises(ValueError):
                self.summarize(**changes)

    def test_missing_is_not_zero_and_recovery_needs_two_observations(self):
        for i in (5, 6, 12):
            decisions = self.data["decisions"][:]
            decisions[i] = "allow"
            with self.assertRaises(ValueError):
                self.summarize(decisions=decisions)
        for index, value in [(5, [6, 0, [[0]*4]*4]), (7, self.data["frames"][6]),
                             (9, [10, 0, [[0]*4]*4]), (11, [12, False, [[16, 0, 16, 0]]*4])]:
            frames = deepcopy(self.data["frames"])
            frames[index] = value
            with self.assertRaises(ValueError):
                self.summarize(frames=frames)

    def test_candidate_remains_in_review(self):
        record = control.read("examples/peer-candidate.json")
        base = control.read()
        lock = control.peer_candidate(base, record)
        self.assertEqual(base, control.read())
        self.assertFalse(control.plan(lock)["release"])
        facts = record["summary"]["peer_monitor"]
        for changes in (dict(unavailable=0), dict(holds=2), dict(auto_promote=True), dict(actor="id")):
            with self.assertRaises(ValueError):
                peer_review.validate(dict(facts, **changes))
