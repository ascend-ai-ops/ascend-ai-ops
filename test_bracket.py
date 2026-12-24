import unittest
from itertools import product

from bracket_plan import BLOCKS,layout,sequence,propose
from bracket_review import independently,score
from rollback_cross import ARMS


def entry(ok=True,n=90,slack=1):
    return dict(viable=ok,resident=n,burst_ns=slack,late=0,protected_late=0)


def row(a,b,c,d):
    return dict(solo=[100,100],shared=[a,b],apart=[c,d])


class Brackets(unittest.TestCase):
    def test_mirror(self):
        for b in BLOCKS:
            self.assertEqual({layout(b[0]+i) for i in "12"},{"compact","striped"})
            a = sequence(b,False)
            self.assertEqual(a,a[::-1])
            self.assertEqual(sequence(b,True),a[:3]+("solo",))

    def test_two_checks(self):
        for statuses in product([True,False],repeat=4):
            for n in (89,90,91):
                for baseline in (89,90,91,100):
                    r = row(*(entry(v,n,s) for v,s in zip(statuses,[1,9,4,5])))
                    r["solo"][0] = baseline
                    plans = propose(dict.fromkeys(ARMS,r))
                    self.assertEqual(plans,dict.fromkeys(ARMS,independently(r)))
                    if baseline==89 or n==89:
                        self.assertFalse(any(plans["fifo"].values()))

    def test_separate_ranking(self):
        r = row(entry(slack=1),entry(slack=9),entry(slack=4),entry(slack=5))
        self.assertEqual(independently(r),dict(latest="shared",confirm="shared",reserve="apart"))
        r["shared"][0]["viable"] = False
        self.assertEqual(independently(r),dict(latest="shared",confirm="apart",reserve="apart"))
        r["apart"][0]["resident"] = 59
        self.assertEqual(independently(r),dict(latest="shared",confirm=None,reserve=None))

    def test_no_credit_for_stale_or_bad_location(self):
        r = row(entry(False),entry(),entry(),entry())
        h = dict(fresh=True,pre=dict.fromkeys(ARMS,r),post=dict.fromkeys(ARMS,r),
                 choices=dict.fromkeys(ARMS,dict(latest="shared",confirm="apart")))
        self.assertEqual(score({"A1":h},"confirm")["saved"],4)
        self.assertEqual(score({"A1":h},"latest")["wrong"],4)
        h["fresh"] = False
        s = score({"A1":h},"confirm")
        self.assertEqual((s["accepted"],s["missed"],s["stale"]),(0,4,4))
