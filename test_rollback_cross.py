from collections import Counter
from itertools import product
from unittest import TestCase

from clock_review import DEADLINE
from dispatch_restore import simultaneous
from matrix_review import CELLS
from rollback_cross import ARMS,design
from rollback_cross_review import capacity,summarize


class Crossover(TestCase):
    def test_pairing(self):
        for seed in range(100):
            p = design(seed)
            self.assertEqual(p[:16],p[16:][::-1])
            self.assertEqual(Counter(p[:16]),Counter(product(CELLS,ARMS)))
            for n in range(0,32,4):
                self.assertEqual(set(c for c,_ in p[n:n+4]),set(CELLS))
                self.assertEqual(set(a for _,a in p[n:n+4]),set(ARMS))

    def test_serial_cost(self):
        items = simultaneous(3)
        self.assertEqual(capacity(items,[DEADLINE//20]*240),dict(cpu_ns=DEADLINE*6,fit=10))
        self.assertEqual(capacity(items,[1]*240)["fit"],60)
        for work in ([1]*239,[0]*240,[True]*240):
            self.assertRaises(ValueError,capacity,items,work)

    def test_compare_both_controls(self):
        def metric(n):
            return dict(steps=n,tenants=[60,n-60],protected=[0] if n==180 else [5],retry=n-120,
                        timely=n,fit=60)
        arms = {k:[metric(152),metric(160)] for k in ARMS}
        arms["protected"] = [metric(180),metric(159)]
        arms["method"] = [metric(156),metric(158)]
        r = summarize({"cell":arms})["cell"]
        self.assertFalse(r["policy"]["below_both"])
        self.assertTrue(r["method"]["below_both"])
        self.assertEqual(r["policy"]["lost_protected"],[1,0])
        self.assertEqual(r["policy"]["learning_loss"],[True,False])
