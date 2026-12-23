from itertools import product
from unittest import TestCase

from clock_review import DEADLINE
from query_pair import score,validate_commands
from rollback_cross import ARMS,paired_plan


class Pair(TestCase):
    def test_identical_commands(self):
        rows = [[i,j] for b in (False,True) for i,j,k in product(range(4),range(4),range(8))
                if ((i+j+k)%4==0)==b]
        c = {m+"/"+e:rows[:] for m in ("decoder","last") for e in ("ort","torch")}
        validate_commands(c)
        c["last/ort"][66] = [7,7]
        self.assertRaises(ValueError,validate_commands,c)

    def test_design(self):
        for seed in range(10):
            p = paired_plan(seed)
            self.assertEqual(p[:16],p[16:][::-1])
            self.assertEqual(set(p[:16]),set(product(product(("decoder","last"),("torch","ort")),ARMS)))

    def test_savings_cannot_offset_misses(self):
        a = dict(protected=[0,5],tenants=[90,90],retry=60,steps=100,p95_ns=DEADLINE,timely=180,cpu_ns=100)
        b = dict(a,cpu_ns=90,steps=90)
        self.assertTrue(score(a,b)["win"])
        self.assertFalse(score(a,dict(b,cpu_ns=91))["win"])
        for k,v in dict(protected=[0,15],tenants=[89,91],retry=59,steps=89,p95_ns=DEADLINE+1,timely=179).items():
            self.assertFalse(score(a,dict(b,**{k:v}))["win"])
