import unittest
from copy import deepcopy

from cpu_sharing import MODES,design,schedule
from cpu_sharing_review import observe,summarize


class Sharing(unittest.TestCase):
    def test_reverse(self):
        for g in "AB":
            modes = design(g)
            self.assertEqual(set(modes[:4]),set(MODES))
            self.assertEqual(modes,modes[::-1])
            for i in range(4):
                self.assertEqual(schedule(42,i),schedule(42,7-i)[::-1])

    def test_placement(self):
        def sample(pid,nice,run):
            return dict(pid=pid,nice=nice,mask=[2],sched=[run,40,5])
        r = dict(original=dict(pid=1,nice=0,mask=[2,4]),mode="both",cpus=[2])
        w = dict(training=dict(train_mask=sample(9,12,0)),threads=[
            dict(infer=sample(1,0,t),learn=sample(9,12,t)) for t in (100,200)])
        self.assertEqual(observe(r,w,"both")["infer"]["run_ns"],100)
        for k,v in (("pid",1),("nice",0),("mask",[2,4]),("sched",[19,30,3])):
            b = deepcopy(w)
            b["threads"][-1]["learn"][k] = v
            self.assertRaises(ValueError,observe,r,b,"both")
        self.assertRaises(ValueError,observe,r,w,"nice")

    def test_per_host_veto(self):
        good = dict(timely=180,p95_ns=1,protected=[0],tenants=[90,90],steps=100,elapsed=20,peak=10)
        d = {g:{k:{m:[good,good] for m in MODES} for k in range(4)} for g in "AB"}
        d["B"][1]["pin"][0] = dict(good,steps=89)
        self.assertEqual(summarize(d)["pin"]["decision"],"keep-reference")
        self.assertEqual(summarize(d)["both"]["decision"],"retest")
