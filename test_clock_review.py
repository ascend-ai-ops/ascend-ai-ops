import unittest

from clock_review import END, MS, ORDER, PHASE, arrivals, review


class TimedReview(unittest.TestCase):
    def setUp(self):
        self.data = dict(auto_promote=False, runs=[])
        for arm in ORDER:
            updates = [] if arm == "solo" else [[0, MS], [END-1, END+MS]]
            version = 1+len(updates)
            final = "b" if updates else "a"
            self.data["runs"].append(dict(
                arm=arm, checkpoint="a", trainer_start="a", trainer_end=final, version=version,
                trainer_cpu_ns=10, infer_cpu_ns=10, changed=False, matches=32, mismatches=0,
                final_eval=dict(digest=final, version=version, exact_matches=32, expected_reward=.7),
                batches=[[t, t+1, t+MS] for t, _ in arrivals()], updates=updates))

    def test_accounting(self):
        row = self.data["runs"][1]
        row["batches"][-1] = [END, END+1, END+MS]
        result = review(self.data)[1]
        self.assertEqual((result["steps"], result["overrun_steps"]), (1, 1))
        self.assertEqual(result["peak"]["requests"], 2400)
        self.assertEqual(result["return"]["late"], 4)
        self.assertEqual(result["pending_at_end"], 4)

    def test_missing_guard(self):
        row = self.data["runs"][2]
        row["updates"] = [[PHASE, PHASE+MS], [PHASE+MS, PHASE+2*MS]]
        with self.assertRaisesRegex(ValueError, "peak guard"):
            review(self.data)

    def test_invalid(self):
        row = self.data["runs"][1]
        for change in (dict(trainer_start="x"), dict(mismatches=1), dict(version=10),
                       dict(batches=row["batches"][:-1]), dict(arm="solo"),
                       dict(updates=[[MS,2*MS],[3*MS,4*MS]])):
            self.data["runs"][1] = {**row, **change}
            with self.assertRaises(ValueError):
                review(self.data)

    def test_retained_runs(self):
        import hashlib
        import json
        from pathlib import Path
        from clock_review import summary, tradeoffs
        folder = Path(__file__).with_name("examples")
        index = json.loads((folder / "clock-index.json").read_text())
        self.assertEqual(set(index), {"51035640968", "51036294709"})
        for run, evidence in index.items():
            payload = (folder / f"clock-{run}.json").read_bytes()
            self.assertEqual(hashlib.sha256(payload).hexdigest(), evidence["file_sha256"])
            data = json.loads(payload)
            self.assertEqual(data["commit"], "ae69d2c23cd1b6da4764eebebfe98be54e37fbf2")
            self.assertEqual(summary(data), evidence["summary"])
            self.assertEqual(tradeoffs(data), evidence["comparison"])
            self.assertFalse(evidence["comparison"]["release"])
