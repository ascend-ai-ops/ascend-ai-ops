from hashlib import sha256
import json
import unittest

from recovery_review import audit
from screening_methods import replay
from site_cost import audit as cost_audit
from test_recovery_site import archive

RUN = "51326185747"
COMMIT = "47af9081a79c357d1909847503dbafc94f874de2"
EVIDENCE = [
    ("journey-51326185747.json","125d566b2dbe917a9833c0473ac10c6b2f5007a146f8bbd966576dfd706ca15c"),
    ("replacement-51326185747.json","0f4953bdc512fa58a0bded2275d2670f3e9826c9d64f7e79ea74bd84c48e6094"),
    ("candidate-1-51326185747.json","6b1e7806778d665acf41629450ff062835ac94efd37d91c68522805472596e2b"),
    ("candidate-2-51326185747.json","ac2775f2b726cba49b51b51281462499feaa04ab83f58769b085a81225498f88"),
    ("candidate-3-51326185747.json","9b17a2f1826efdb0c1c7d24497adfa8ee4ab4b16d70398d68bc21cdfde21b19b"),
    ("cost-51326185747.json","463721793e805e4aa3cd3fc55f2887bbffe7f22f7f1038ca19c4d54392068e5c"),
]


class ReaderOrder(unittest.TestCase):
    def setUp(self):
        self.raw = archive(*EVIDENCE[0])
        self.report,*self.sites,self.clock = [json.loads(archive(*item)) for item in EVIDENCE[1:]]

    def inspect(self):
        return audit(self.raw,self.report,COMMIT,RUN,sha256(self.raw).hexdigest(),
                     self.report["origin"],self.sites)

    def test_reader_in_live_order(self):
        check = self.inspect()
        self.assertEqual((check["checkpoints"],check["accepted_batches"],check["release"]),(3,1,False))
        self.assertTrue(all(r["runtime"]["packages"]["ray"] is None for r in self.sites))
        jobs = cost_audit(self.clock,COMMIT,RUN,self.sites)
        self.assertEqual(sum(r["downloaded"] for r in jobs["sites"]),1)
        proposals = replay(json.loads(self.raw))
        self.assertEqual(proposals["passes_contract"],[False,True])
        self.assertFalse(proposals["release"])

    def test_disputed_image(self):
        self.report["runtime"]["image"] = "sha256:"+"0"*64
        with self.assertRaisesRegex(ValueError,"changed reader"):
            self.inspect()

    def test_extra_ray(self):
        self.sites[0]["runtime"]["packages"]["ray"] = "2.56.0"
        with self.assertRaisesRegex(ValueError,"reader runtime"):
            self.inspect()
