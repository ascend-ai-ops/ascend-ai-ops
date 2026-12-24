import unittest

from clock_review import DEADLINE,END
from delivery_slack import margins,report,witness
from topology_evidence import load


class DeadlineMargin(unittest.TestCase):
    def test_lost_first_reply(self):
        items = [(0,0,3,False),(7,0,3,True),(END-10,1,3,False)]
        records = [(0,0,1,None),(7,8,DEADLINE+1,None),(END-10,END-10,END+2,None)]
        self.assertEqual(margins(items,records),dict(all_ns=-2,protected_ns=-1))
        records[1] = (7,8,DEADLINE,None)
        self.assertEqual(margins(items,records)["protected_ns"],0)

    def test_threshold_requires_both_outcomes(self):
        def row(ns,ok):
            return dict(before=dict(all_ns=ns),met=ok)
        for rows in ([],[row(3,True)],[row(2,False)],[row(2,False),row(3,True)]):
            self.assertIsNone(witness(rows))
        self.assertIsNotNone(witness([row(3,True),row(3,False)]))

    def test_retained_witness(self):
        d = report(load())
        self.assertFalse(d["release"])
        for m in ("apart","solo"):
            pair = d["witnesses"][m]
            self.assertEqual(pair["wrong"]["before"]["all_ns"],9678308)
            self.assertEqual(pair["correct"]["before"]["all_ns"],9504369)
            self.assertEqual(pair["wrong"]["after"]["all_ns"],-3141049)
            self.assertEqual(pair["correct"]["after"]["all_ns"],1632937)
