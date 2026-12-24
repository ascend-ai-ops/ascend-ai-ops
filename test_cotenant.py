from copy import deepcopy
from unittest import TestCase

from attention_evidence import load
from attention_plan import ENGINES
from cotenant_plan import METHODS,layout,options,origin,partition,propose
from cotenant_review import prior_window,qualify,rerank,score
from test_attention import sample


def measurements():
    return {pool:{mode:{"fifo":dict(sample(cpu_ns=6_000_000 if mode=="table" else 9_000_000),
                                     resident=100)} for mode in ENGINES} for pool in ("shared","apart")}


class Placement(TestCase):
    def test_alternation(self):
        self.assertEqual(partition([0,1,2,3]),dict(shared=[0,1],apart=[2,3]))
        self.assertRaises(ValueError,partition,[0,1,1,3])
        for g in "ABCD":
            self.assertEqual(layout(g,False)[::-1],layout(g,True))
        self.assertEqual(sum(origin(g)=="shared" for g in "ABCD"),2)

    def test_other_tenant_and_no_grant(self):
        rows = measurements()
        for mode in ENGINES:
            rows["shared"][mode]["fifo"]["resident"] = 89
        ranked = options(rows,"fifo")
        self.assertEqual(propose("shared",ranked,["shared"]),dict.fromkeys(METHODS))
        self.assertEqual(propose("shared",ranked,["apart","shared"]),
                         dict(home=None,overflow="apart/last",joint="apart/last"))
        self.assertEqual(propose("shared",ranked,[]),dict.fromkeys(METHODS))

    def test_independent_ranking(self):
        for prior in (59,60,89,90,100):
            for steps in (96,100,109,120):
                r = measurements()
                r["apart"]["last"]["fifo"]["timely"] = 179
                r["shared"]["table"]["fifo"].update(resident=prior,steps=steps,duration_ns=7_000_000)
                for home in ("shared","apart"):
                    a = propose(home,options(r,"fifo"),["shared","apart"])
                    self.assertEqual(a,rerank(qualify(r,"fifo"),home))

    def test_which_orders_were_saved(self):
        choices = dict(home="shared/last",overflow="shared/last",joint="apart/table")
        bad = dict(veto=["resident"],late=0,protected_late=0)
        good = dict(bad,veto=[])
        item = dict(predicted=choices,home="shared",actual={"shared/last":bad,"apart/table":good})
        self.assertEqual(score([item],"joint")["saved"],1)
        self.assertEqual(score([item],"home")["resident"],1)
        item["actual"] = {"shared/last":good,"apart/table":bad}
        self.assertEqual(score([item],"joint")["harmed"],1)

    def test_common_clock_and_progress(self):
        r = load()["early"]["A"]["early"]["trials"][0]["receipt"]
        new = r["runs"][0]
        w = deepcopy(new)
        t = w["start"]
        w.update(ready=t-200,received=t-100,finish=t+w["training"]["updates"][-1][1]+50)
        mask = r["cpus"]
        args = new,mask,t-300,w["finish"]+1
        self.assertEqual(prior_window(w,*args),len(w["training"]["updates"])-1)
        w["start"] += 1
        self.assertRaisesRegex(ValueError,"unpaired",prior_window,w,*args)
        w["start"] -= 1
        self.assertRaisesRegex(ValueError,"resident placement",prior_window,w,new,[],*args[2:])
