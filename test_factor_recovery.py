import unittest
from factor_methods import propose
from factor_recovery import Shadow,drill,probe
from test_factor_methods import fixture


class IndependentReturn(unittest.TestCase):
    def setUp(self):
        self.data = fixture()
        self.plan = propose(self.data,dict(run="dev"),dict(run="fresh"))

    def test_all_return_orders(self):
        proof = drill(self.data,self.plan)
        self.assertEqual(proof["replays"],12)
        self.assertFalse(proof["release"])

    def test_stale_and_cross_run_rollback(self):
        a = Shadow(self.plan,"delivery","mean")
        b = Shadow(dict(self.plan,trial="another"),"delivery","mean")
        token = a.stage("method","worst_regret")
        b.stage("method","worst_regret")
        with self.assertRaisesRegex(ValueError,"foreign"):
            b.restore(token)
        with self.assertRaisesRegex(ValueError,"already staged"):
            a.stage("method","observed")
        a.restore(token)
        current = a.stage("method","worst_regret")
        with self.assertRaisesRegex(ValueError,"stale"):
            a.restore(token)
        a.restore(current)

    def test_dispatch_probe_checks_order_not_only_count(self):
        old = probe([["reserve","raw"]]*2)["paced"]
        new = probe([["reserve","priority"]]*2)["paced"]
        self.assertEqual(old["calls"],new["calls"])
        self.assertNotEqual(old["dispatch"],new["dispatch"])
