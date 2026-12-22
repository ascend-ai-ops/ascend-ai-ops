from copy import deepcopy
import unittest

import control
import load_review


class LoadReview(unittest.TestCase):
    def setUp(self):
        self.record = control.read("examples/load-candidate.json")
        self.data = self.record["summary"]["load_trial"]

    def test_review_only(self):
        base = control.read()
        original = deepcopy(base)
        lock = control.load_candidate(base, self.record)
        self.assertEqual(base, original)
        self.assertFalse(control.plan(lock)["release"])
        self.assertEqual(len(self.data["windows"]), 54)
        self.assertIsNone(self.record["summary"]["score"])

    def test_reject_missing_reordered_or_tampered(self):
        for mutate in (
            lambda d: d["windows"].pop(),
            lambda d: d["windows"].reverse(),
            lambda d: d["windows"][0]["chunks_ns"].pop(),
            lambda d: d["windows"][0]["chunks_ns"][1].__setitem__(0, 0),
            lambda d: d["windows"][0]["p95_ns"].__setitem__(2, 0),
            lambda d: d["metrics"]["peak"]["switch"].update(faster_than_fixed4=7),
            lambda d: d.update(auto_promote=True),
        ):
            data = deepcopy(self.data)
            mutate(data)
            with self.assertRaises(ValueError):
                load_review.validate(data)
