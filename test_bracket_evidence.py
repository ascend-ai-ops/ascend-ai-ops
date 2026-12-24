from copy import deepcopy
import unittest

from bracket_evidence import REV,RUN,load,replay,summarize
from bracket_review import audit,inspect
from proposal_replay import order


class HeldForecast(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = load()
        cls.key = RUN+"-1"

    def test_seal(self):
        ticket = deepcopy(self.d["early"]["A1"])
        ticket["choices"]["fifo"].clear()
        with self.assertRaisesRegex(ValueError,"unsealed forecasts"):
            inspect(ticket,self.d["later"]["A1"],"A1",REV,self.key,order())

    def test_reused_observation(self):
        d = deepcopy(self.d["early"]["A1"]["early"])
        d["samples"][4] = d["samples"][1]
        with self.assertRaisesRegex(ValueError,"wrong reservation"):
            audit(d,"A1",REV,self.key,False,order())

    def test_switched_host(self):
        d = deepcopy(self.d["later"]["B2"])
        d["host"] = self.d["later"]["A2"]["host"]
        with self.assertRaisesRegex(ValueError,"changed site"):
            inspect(self.d["early"]["B2"],d,"B2",REV,self.key,order())

    def test_outcomes(self):
        r = replay(self.d)
        s = summarize(self.d,r)
        self.assertFalse(r["release"])
        self.assertEqual(r["repeat"],[])
        self.assertEqual(s["sensitivity"]["dependent"],5)
        self.assertEqual(s["sensitivity"]["only_lower_feasible"],2)
        self.assertEqual([len(s["sensitivity"]["affected"][m]) for m in ("latest","confirm","reserve")],[3,3,2])
        self.assertEqual([r["scores"][m]["good"] for m in ("latest","confirm","reserve")],[13,13,14])
        self.assertEqual([len(s["unstable"]),len(s["changes"])],[4,0])
        for m,v in r["scores"].items():
            self.assertEqual(v["accepted"],v["good"]+v["wrong"])
            self.assertEqual(v["good"]-r["scores"]["latest"]["good"],v["saved"]-v["lost"])
            self.assertEqual(v["good"],sum(site[m]["good"] for site in s["sites"].values()))
