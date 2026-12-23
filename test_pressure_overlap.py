from collections import Counter
import unittest

from delivery_pressure import select,THRESHOLD
from pressure_overlap import blocks,POLICIES
from slot_protocol import MS


class Overlap(unittest.TestCase):
    def test_seed_and_reverse(self):
        a,b = [list(blocks(i)) for i in (10,11)]
        self.assertNotEqual(a,b)
        self.assertEqual(len(a),144)
        self.assertEqual(Counter(c["mode"] for c in a),{m:36 for m in POLICIES})
        self.assertEqual(sum(bool(c["second_ms"]) for c in a),72)
        pairs = {}
        for c in a:
            k = c["stratum"],c["repeat"]
            pairs.setdefault(k,{True:[],False:[]})[c["reverse"]].append(c)
        for p in pairs.values():
            for l,r in zip(p[True],p[False][::-1]):
                self.assertEqual(dict(l,reverse=False,block=0),dict(r,block=0))

    def test_protected_slack(self):
        self.assertTrue(select("borrow",15,THRESHOLD,False,9*MS))
        self.assertFalse(select("guarded",15,THRESHOLD,False,9*MS))
        self.assertFalse(select("guarded",17,THRESHOLD,False,100*MS))
        self.assertTrue(select("guarded",17,THRESHOLD,False,100*MS+1))
        self.assertFalse(select("guarded",17,THRESHOLD,True,120*MS))
        self.assertTrue(select("guarded",16,THRESHOLD,True,-1))
