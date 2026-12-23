from itertools import product
import unittest

from factor_protocol import ARMS,CELLS,MODES,SHAPES,blocks,flags
from factor_review import decide,effects
from slot_queue import Queue
from slot_review import verify_queue


class DispatchFactors(unittest.TestCase):
    def test_equal_work_and_rotation(self):
        for sample in ("a","b"):
            rows = list(blocks(88,sample))
            for arm,shape in product(ARMS,SHAPES):
                cases = [x for x in rows if (x["arm"],x["shape"])==(arm,shape)]
                for m in CELLS:
                    self.assertEqual(sorted([v for v in r["order"] if v!="raw"].index(m)
                                            for r in cases),list(range(4)))
                self.assertEqual(sorted(c["order"].index("raw") for c in cases),[0,0,4,4])
            for i in range(0,len(rows),4):
                group = rows[i:i+4]
                self.assertEqual(len({(r["arrival"],len(r["due"])) for r in group}),1)
                for case in group:
                    self.assertEqual(case["due"],sorted(case["due"]))
                    self.assertEqual(len(set(case["due"]))<len(case["due"]),case["shape"]=="burst")

    def test_no_priority_merges_or_overtakes_in_merge_only(self):
        for mode in MODES:
            f = flags(mode)
            groups = []
            done = set()
            def single(i):
                groups.append([i])
                return i
            def merge(i,j):
                groups.append([i,j])
                return i,j
            q = Queue(35,f["bounded"],iter(range(500)).__next__,done.__contains__,
                      single,single,merge if f["merge"] else None,f["prioritize"])
            for i in range(35):
                q.admit(i,False)
            done.update(range(35))
            q.pump()
            order = sum(groups,[])
            self.assertEqual(sorted(order),list(range(35)))
            self.assertEqual(order!=sorted(order),f["prioritize"])
            self.assertEqual(any(len(g)>1 for g in groups),f["merge"])
            self.assertTrue(all(i%16 for g in groups if len(g)>1 for i in g))
            calls = [None]*35
            for g in groups:
                sent = q.work[g[0]][0]+1
                for i in g:
                    calls[i] = [sent,0,sent,sent+1,64]
            if f["bounded"]:
                row = dict(prioritize=f["prioritize"],admissions=[x+1 for x in q.admissions],
                           calls=calls,merge_limit=2 if f["merge"] else 1)
                self.assertEqual(bool(verify_queue(row)),f["prioritize"])

    def test_ordinary_veto_and_untested_switches(self):
        base = dict(ordinary=3,priority=1,miss=6)
        good = dict(ordinary=2,priority=0,miss=3,updates=48,late=0,merged=5,overtakes=1)
        groups = {s:{t:dict(raw=base,both=dict(good)) for t in SHAPES} for s in ("a","b")}
        self.assertEqual(decide(groups,"both")["status"],"review")
        groups["a"]["burst"]["both"].update(ordinary=4,miss=4)
        self.assertIn("a/burst/ordinary",decide(groups,"both")["reasons"])
        for table in groups["b"].values():
            table["both"]["merged"] = 0
        self.assertIn("b/unobserved/merged",decide(groups,"both")["reasons"])
        cells = {m:dict(miss=x) for m,x in zip(MODES,[10,9,11,5,3])}
        self.assertEqual(effects(cells,"miss")["interaction"],-4)
