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


class Evidence(unittest.TestCase):
    def test_archive_and_matrix(self):
        from site_replay import replay
        pairs = replay()
        self.assertEqual(len(pairs),66)
        for case,event,out in pairs:
            self.assertIs(out["apply"],False)
            self.assertIs(out["experiment"],False)
            route = {"normal":"east","restored":"east","rediscover":"west"}.get(case)
            if route and (event in ("initial","stable","recovering","stable_again") or
                          (route=="west" and event=="port_down")):
                self.assertEqual((out["mode"],out["route"],out["streams"]),
                                 ("shadow",route,3 if route=="east" else 2))
            else:
                self.assertEqual(out["mode"],"hold")

    def test_clamp_and_lost_confirmation(self):
        from site_replay import load_site, overlay, EXAMPLES, METRICS
        import json
        sample = load_site()[0]
        rows = json.loads((EXAMPLES/METRICS).read_bytes())["events"][1]["rows"]
        mount = sample["inventory"]["services"]["east"]["mount"]
        mount["available"] = 1600*2**20
        self.assertEqual(overlay(sample,rows)["streams"],1)
        mount["inodes"] = 4
        self.assertEqual(overlay(sample,rows)["mode"],"hold")
        sample["outcome"] = None
        self.assertEqual(overlay(sample,rows)["reason"],"unconfirmed_read")

    def test_cross_source_rejection(self):
        from copy import deepcopy
        import json
        from site_replay import EXAMPLES, SITE, audit
        data = json.loads((EXAMPLES/SITE).read_bytes())
        for keys,value in [((1,"outcome","status"),200),((2,"decision","route"),"east"),
                           ((3,"inventory","services","west","volume"),"site-west"),
                           ((4,"outcome"),{}),((5,"inventory","age_ms"),5001),
                           ((0,"inventory","services","west","mount","group"),"e"*64)]:
            candidate = deepcopy(data)
            dst = candidate["frames"]
            for k in keys[:-1]:
                dst = dst[k]
            dst[keys[-1]] = value
            with self.assertRaises(ValueError):
                audit(candidate,candidate["commit"],candidate["run"])
