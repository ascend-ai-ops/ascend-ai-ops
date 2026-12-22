import unittest
from pulse_review import summarize, TEST, ARMS
from clock_review import MS


class PlacementTest(unittest.TestCase):
    def test_counter_bounds_and_queue(self):
        row = dict(arm="pinned", train_mask=[2], infer_mask=[2],
                   counters=[[4,200],[5,270]], batch_cpu=[500000], infer_cpu_ns=600000,
                   batches=[[21*MS,22*MS,23*MS]])
        def audit(**overrides):
            return summarize(dict(row, **overrides), [2,3], [(0,16)])
        result = audit()
        self.assertEqual(result["late_before_decode"], 16)
        self.assertEqual(result["late_with_throttle"], 16)
        self.assertEqual(result["throttled_us"], 70)
        self.assertEqual(result["cpu_ns"], 500000)
        self.assertEqual(result["wall_ns"], 2*MS)
        for key,value in dict(train_mask=[3], infer_mask=[2,3], arm="mixed",
                              counters=[[5,300],[5,270]], batch_cpu=[600001],
                              infer_cpu_ns=0).items():
            with self.assertRaises(ValueError):
                audit(**{key:value})

    def test_balanced_order(self):
        for arm in ARMS:
            self.assertEqual([TEST[i::3].count(arm) for i in range(3)], [2]*3)

    def test_replay(self):
        from pulse_archive import replay, totals
        results = replay()
        self.assertEqual(set(results), {"51045491462", "51046633567"})
        for run, study in results.items():
            summary = totals(study)
            self.assertFalse(study["release"])
            self.assertEqual(summary["impossible"], 0)
            self.assertEqual(summary["pinned"]["passed"], 3)
            self.assertEqual(summary["pinned"]["total"]["throttled"], 3)
            for arm in ARMS:
                self.assertEqual(summary[arm]["total"]["late"], 0)
        second = results["51046633567"]["groups"]
        self.assertEqual([i for i,g in enumerate(second, 1)
                          if "progress" in g["decisions"]["pinned"]["failed"]], [3,6])
