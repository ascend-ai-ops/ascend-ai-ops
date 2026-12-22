import unittest
from noise_review import split, thresholds, decide, BLOCKS
from pressure import audit_signals, schedule, MS


class NoiseTest(unittest.TestCase):
    def test_matched_work(self):
        self.assertEqual(sorted(n for t,n in split()), sorted(n for t,n in schedule("compressed")))
        self.assertNotEqual(split(), schedule("compressed"))
        self.assertEqual(len(set(BLOCKS)), 6)

    def test_freeze(self):
        cells = [dict(steps=101 + j, peak=100 + i*j) for i in range(12) for j in (0,1)]
        self.assertEqual(thresholds(cells), dict(noise_ns=10, gaps_ns=list(range(12)), target=92))
        with self.assertRaises(ValueError):
            thresholds(cells[:-2])

    def test_gates(self):
        base = dict(peak=100, quiet=20, matches=32, steps=100, late=0)
        row = dict(base, peak=89, steps=90, pending=0, limits=1, stale=False)
        limits = dict(noise_ns=10, target=90)
        self.assertTrue(decide(base, row, limits)["eligible"])
        for k,v in dict(peak=90, steps=89, matches=31, late=1, pending=1,
                        limits=0, stale=True, quiet=21).items():
            self.assertFalse(decide(base, dict(row, **{k:v}), limits)["eligible"])
        self.assertFalse(decide(base,row,dict(limits,noise_ns=11))["eligible"])

    def test_protection_cannot_be_claimed_ahead_of_schedule(self):
        row = dict(arm="protected", batches=[[0,1,4*MS],[4*MS+2,5*MS,7*MS],[7*MS+2,8*MS,9*MS]],
                   published=[4*MS+1,7*MS+1,9*MS+1], updates=[[0,20*MS]],
                   reads=[[20*MS,3,"protect"]])
        timeline = [(0,4),(3*MS,4),(6*MS,4)]
        self.assertEqual(audit_signals(row, timeline, True, 100), 0)
        with self.assertRaises(ValueError):
            audit_signals(row, timeline, True, 50)
        row['reads'][0][2] = "limit"
        self.assertEqual(audit_signals(row, timeline, True, 50), 1)

    def test_reject_changed_threshold_or_promotion(self):
        import json
        from pathlib import Path
        from noise_review import assess
        report = json.loads((Path(__file__).parent / "examples/noise-51040933505.json").read_text())
        with self.assertRaisesRegex(ValueError, "invalid study"):
            assess(dict(report, auto_promote=True))
        report["limits"]["noise_ns"] -= 1
        with self.assertRaisesRegex(ValueError, "threshold changed"):
            assess(report)

    def test_published_decisions(self):
        from noise_archive_review import diagnostics, replay
        results = replay()
        self.assertEqual(set(results), {"51040933505", "51042482712"})
        a, b = results["51040933505"], results["51042482712"]
        self.assertEqual([r["limits"]["noise_ns"] for r in (a,b)], [3158846, 11360401])
        self.assertEqual(diagnostics(a)["impossible"], [2,5])
        self.assertEqual(diagnostics(b)["impossible"], list(range(1,7)))
        self.assertEqual(diagnostics(b)["late"], dict(mixed=0, feedback=84, protected=0))
        self.assertEqual(a["groups"][2]["decisions"]["protected"]["failed"], ["acted"])
        for result in results.values():
            self.assertFalse(result["release"])
            for group in result["groups"]:
                self.assertFalse(any(d["eligible"] for d in group["decisions"].values()))

    def test_late_cluster(self):
        import json
        from pathlib import Path
        from noise_archive_review import late_batches
        report = json.loads((Path(__file__).parent / "examples/noise-51042482712.json").read_text())
        rows = list(late_batches(report))
        self.assertEqual({(r["group"], r["arm"]) for r in rows}, {(5, "feedback")})
        self.assertEqual([r["due"] for r in rows], [i*MS for i in range(1340,1352,2)])
        self.assertEqual(sum(r["size"] for r in rows if r["wait"] > 20*MS), 36)
        self.assertTrue(all(r["first"] + r["remaining"] < 9*MS for r in rows))
