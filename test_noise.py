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
