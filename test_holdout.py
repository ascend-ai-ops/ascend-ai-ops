import unittest
from holdout import design,schedule,ARMS
from holdout_review import score,verdict
from proposal import propose


class BlindTest(unittest.TestCase):
    def test_design(self):
        self.assertEqual(propose()["selected"],{"P0":"defer","P1":"buffer"})
        for seed in range(12):
            for i in range(3):
                self.assertEqual({g["order"][i] for g in design(seed)},set(ARMS))
            items=schedule(seed,"retry")
            self.assertEqual(len(items),240)
            self.assertEqual(len({rid for _,rid,_,_ in items}),180)

    def test_split(self):
        base=dict(wait=100,protected=[5],timely=100,steps=100,matches=32)
        win=score(base,dict(base,wait=90),True)
        fail=score(base,dict(base,wait=1,protected=[],timely=120),True)
        self.assertEqual(fail,dict(win=False,veto=["protected"]))
        v=verdict([dict(P0=fail,P1=win)]*12)
        self.assertEqual(v["strategies"]["P1"]["strategy"],"retest")
        self.assertEqual(v["method"],"retain-P0")
        self.assertFalse(v["release"])
