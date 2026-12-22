import unittest
from pressure import Pressure, MS, PEAKS, schedule, audit_signals


class FeedbackTests(unittest.TestCase):
    def test_trigger_and_recovery(self):
        rule = Pressure()
        for wait in [500000, 0, 0]:
            self.assertFalse(rule.observe(wait))
        self.assertTrue(rule.observe(500000))
        for wait in [0]*5 + [250000] + [0]*5:
            self.assertTrue(rule.observe(wait))
        self.assertFalse(rule.observe(249999))

    def test_equal_work(self):
        for name in PEAKS:
            timeline = schedule(name)
            self.assertEqual(sum(size for _,size in timeline), 2640)
            self.assertEqual(sum(size==16 for _,size in timeline), 150)
            self.assertEqual(len(set(t for t,_ in timeline)), 210)

    def test_causal_feedback(self):
        timeline = [(0,4), (10*MS,4)]
        batches = [[MS,2*MS,3*MS],[11*MS,12*MS,13*MS]]
        row = dict(arm="feedback", batches=batches, published=[4*MS,14*MS],
                   updates=[[0,15*MS],[30*MS,70*MS]],
                   reads=[[15*MS,2,"limit"],[70*MS,2,"hold"]])
        self.assertEqual(audit_signals(row,timeline),1)
        for change in [dict(published=[4*MS,16*MS]),dict(reads=[[15*MS,2,"run"],[70*MS,2,"hold"]]),
                       dict(updates=[[0,15*MS],[29*MS,70*MS]]),
                       dict(reads=row["reads"]+[[80*MS,2,"hold"]],
                            updates=row["updates"]+[[72*MS,80*MS]])]:
            with self.assertRaises(ValueError):
                audit_signals({**row,**change},timeline)
