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

    def test_idle_wake_lag_is_not_backlog(self):
        row = dict(arm="feedback", batches=[[MS,2*MS,3*MS],[11*MS,12*MS,13*MS]],
                   published=[4*MS,14*MS], updates=[[0,15*MS]], reads=[[15*MS,2,"run"]])
        self.assertEqual(audit_signals(row, [(0,4),(10*MS,4)], True), 0)
        with self.assertRaises(ValueError):
            audit_signals(row, [(0,4),(10*MS,4)])

    def test_budget_and_throttle_after_overlap(self):
        from pressure import BUDGET, END, TRACES, pause_ns
        self.assertEqual(BUDGET, 90*MS)
        self.assertEqual(pause_ns(9*MS, BUDGET, 0), 2*MS)
        self.assertEqual(pause_ns(9*MS, 17, 0), 17)
        self.assertEqual(pause_ns(9*MS, BUDGET, END-9), 9)
        for name in TRACES:
            self.assertEqual(sum(n for t,n in schedule(name)),2640)
        row = dict(arm="feedback", batches=[[0,1,4*MS],[4*MS+2,5*MS,7*MS],[7*MS+2,8*MS,9*MS]],
                   published=[4*MS+1,7*MS+1,9*MS+1], updates=[[0,10*MS],[12*MS,16*MS]],
                   reads=[[10*MS,3,"limit"],[16*MS,3,"limit"]])
        timeline = [(0,4),(3*MS,4),(6*MS,4)]
        self.assertEqual(audit_signals(row,timeline,True),2)
        row['updates'][1][0] -= 1
        with self.assertRaises(ValueError):
            audit_signals(row,timeline,True)

    def test_audit_without_intervention_is_not_a_win(self):
        import hashlib
        import json
        from pathlib import Path
        from pressure import assess
        folder = Path(__file__).with_name("examples")
        index = json.loads((folder / "pressure-index.json").read_text())
        self.assertEqual(set(index), {"51037940558","51038163117"})
        for run, record in index.items():
            raw = (folder / f"pressure-{run}.json").read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(), record["raw"])
            data = json.loads(raw)
            self.assertEqual(data["commit"],record["commit"])
            proof = assess(data)
            self.assertEqual(proof,record["review"])
            self.assertFalse(proof["release"])
            if run == "51037940558":
                for pair in proof["pairs"]["split"]:
                    self.assertTrue(pair["floor"])
                    self.assertFalse(pair["acted"])
                    self.assertFalse(pair["eligible"])
