import unittest

from evening import ARMS, audit, simulate, trace


class EveningTests(unittest.TestCase):
    def test_contention(self):
        for arm, expected in zip(ARMS, [(1, 22, 12), (6, 21, 11), (6, 24, 12), (6, 24, 12)]):
            result = simulate(arm)
            self.assertEqual(result["held"], [9])
            self.assertEqual(tuple(result["scores"][k]["on_time"]
                                   for k in ("alarm", "api", "train")), expected)

    def test_reject_tampering(self):
        for receipts in ([[1, 2, [0]]], [[9, 1, [0]]], [[1, 0, [0, 1]]],
                         [[1, 0, [0]], [2, 0, [0]]], [[1, 0, [0]], [1, 0, [1]]],
                         [[0, 1, [5]]], [[1, 0, [99]]]):
            with self.assertRaises(ValueError):
                audit(trace(), receipts, [9], "paired")

    def test_late_peak_counterexample(self):
        self.assertEqual(simulate("paired", 20)["unfinished"], 2)

    def test_all_peak_offsets(self):
        for start in range(21):
            report = simulate("balanced", start)
            self.assertEqual(report["unfinished"], 0)
            self.assertEqual(report["scores"]["train"]["on_time"], 12)
            self.assertEqual(report["scores"]["api"]["on_time"], 24)
            self.assertEqual(report["scores"]["alarm"]["on_time"],
                             6 if start <= 9 < start + 4 else 8)

    def test_closing_window(self):
        for start in range(21):
            r = simulate("closing", start)
            self.assertEqual(r["unfinished"], 0)
            self.assertLessEqual(r["scores"]["api"]["p95_ticks"], 2)
            self.assertEqual(r["scores"]["train"]["on_time"], 12)
            self.assertEqual(r["scores"]["alarm"]["on_time"], 6 if start <= 9 < start+4 else 8)

    def test_review_rejects_false_success(self):
        from evening_review import EXPECTED, EXTRA, review
        results = {}
        for case in EXPECTED + EXTRA:
            arm, peak = case.split("-")
            results[case] = simulate(arm, int(peak))
        data = dict(commit="candidate", actors=3, returned=3, dedicated_calls=0,
                    auto_promote=False, confirmed_epochs=200, results=results,
                    shared_calls=sum(len(r["receipts"]) for r in results.values()))
        self.assertFalse(review(data, "candidate")["release"])
        for change in [dict(returned=2), dict(dedicated_calls=1), dict(confirmed_epochs=199),
                       dict(auto_promote=True), dict(commit="other")]:
            with self.assertRaises(ValueError):
                review({**data, **change}, "candidate")
        results["closing-7"]["scores"]["alarm"]["on_time"] = 8
        with self.assertRaises(ValueError):
            review(data, "candidate")

    def test_retained_second_run(self):
        import json
        from pathlib import Path
        from evening_review import review
        data = json.loads(Path(__file__).with_name("examples").joinpath("evening-v2.json").read_text())
        proof = review(data, "5958aa4a93bd1bdccf56518a1103ff0a2367f5b5", extra=False)
        self.assertEqual(proof["windows"]["paired-20"]["pending"], 2)
        self.assertEqual(proof["windows"]["balanced-20"]["pending"], 0)
