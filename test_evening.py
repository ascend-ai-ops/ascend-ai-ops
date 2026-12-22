import unittest

from evening import ARMS, audit, simulate, trace


class EveningTests(unittest.TestCase):
    def test_contention(self):
        for arm, expected in zip(ARMS, [(1, 22, 12), (6, 21, 11), (6, 24, 12)]):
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
