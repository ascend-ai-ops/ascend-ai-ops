import unittest

from site_path import choose


class Discovery(unittest.TestCase):
    def setUp(self):
        port = dict(up=True,carrier=1,mtu=1500)
        services = {k:dict(ports={k:dict(port)},volume="site-"+k,read_only=True,
                     mount=dict(matches=True,readonly=True,object="expected",group="shared"))
                    for k in ("east","west")}
        self.frame = dict(client=dict(ports={k:dict(port) for k in services}),services=services,age_ms=1)

    def route(self):
        result = choose(self.frame,"expected",True)
        self.assertFalse(result["write"])
        self.assertEqual(result["redundancy"],"unverified")
        return result["route"]

    def test_revoke_and_stale(self):
        self.assertIsNone(choose(self.frame,"expected",1)["route"])
        for age in (-1,True,5001):
            self.frame["age_ms"] = age
            self.assertIsNone(self.route())

    def test_correlation(self):
        self.assertEqual(choose(self.frame,"expected",True)["filesystems"],1)
        self.assertEqual(self.route(),"east")
        self.frame["client"]["ports"]["east"]["carrier"] = 0
        self.assertEqual(self.route(),"west")
        self.frame["services"]["west"]["volume"] = "site-east"
        self.assertIsNone(self.route())

    def test_second_source_and_content(self):
        self.frame["services"]["east"]["mount"]["readonly"] = False
        self.assertEqual(self.route(),"west")
        self.frame["services"]["west"]["mount"]["object"] = "different"
        self.assertIsNone(self.route())
