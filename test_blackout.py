import unittest
from blackout_review import recovery


class MonitorTest(unittest.TestCase):
    def test_recovery_requires_two_distinct_generations(self):
        first = dict(at=10,epoch=[2],online=[0],training=[1],up=[1],failed=1)
        second = dict(first,at=20,epoch=[3])
        self.assertTrue(recovery([first,second]))
        self.assertFalse(recovery([second]))
        self.assertFalse(recovery([second,second]))
        for key,value in dict(at=10,epoch=[2],online=[1],training=[],up=[0],failed=0).items():
            self.assertFalse(recovery([first,dict(second,**{key:value})]))

    def test_flap_invalidates_first_success(self):
        one = dict(at=1,epoch=[2],online=[0],training=[1],up=[1],failed=1)
        two = dict(one,at=10,epoch=[3],failed=2)
        three = dict(two,at=20,epoch=[4])
        self.assertFalse(recovery([one,two]))
        self.assertFalse(recovery([one,dict(two,failed=1,at=2_000_000_002)]))
        self.assertTrue(recovery([one,two,three]))


class BlackoutTest(unittest.TestCase):
    def test_records_and_rejections(self):
        from pathlib import Path
        import hashlib
        import json
        from blackout_review import audit
        folder = Path(__file__).parent/"examples"
        index = json.loads((folder/"blackout-index.json").read_text())
        self.assertEqual(set(index), {"51067866867","51068681020"})
        for run,item in index.items():
            raw = (folder/f"blackout-{run}.json").read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(), item["raw"])
            d = json.loads(raw)
            self.assertEqual(audit(d,item["commit"]),item["result"])
            self.assertFalse(item["result"]["release"])
            self.assertEqual(bool(d.get("flap")),run=="51068681020")
            for entry,key,value in [
                (d["probes"][2],"revoked",False),
                (d["probes"][1],"decision","executed"),
                (d["probes"][3],"count",1),
                (d["probes"][4],"nonce",d["probes"][0]["nonce"]),
                (d["readings"][1],"up",[1]),
                (d["readings"][-1],"failed",d["readings"][-2]["failed"]+1),
                (d["admission"],1,True),
                (d,"admitted_ns",d["readings"][-1]["at"]-1)]:
                with self.subTest(run=run,key=key):
                    old = entry[key]
                    entry[key] = value
                    with self.assertRaises(ValueError):
                        audit(d,item["commit"])
                    entry[key] = old
