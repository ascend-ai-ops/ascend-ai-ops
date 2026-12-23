from hashlib import sha256
import json
from pathlib import Path
import unittest

from confluence_review import audit
from queue_questions import challenge

SHA = "2f045a9925c61a8c648c1c9fcb034fe17c7ef841"


def load():
    raw = Path(__file__).with_name("examples").joinpath("confluence-51281581514.json").read_bytes()
    if sha256(raw).hexdigest()!="c992c6d0417ac1b5562d7a05045abf5ee5ebae50ca6d2482fd0368664f05cc4e":
        raise ValueError("modified rate challenge")
    return json.loads(raw)


class RateEvidence(unittest.TestCase):
    def test_telemetry_disagreement(self):
        result = audit(load(),SHA)
        self.assertFalse(result["release"])
        for n in (0,1):
            for mode,late in (("last",[2,3,9]),("validated",[9]),("reserve",[])):
                r = result["results"][f"{n}-{mode}"]
                self.assertEqual(r["late_frames"],late)
                self.assertEqual(r["charged"],2)

    def test_insufficient_observations(self):
        outcome = challenge(load())
        self.assertEqual(outcome["transfer_pairs"],30)
        self.assertEqual(outcome["estimated"],dict(false_accept=8,false_reject=0))
        self.assertEqual(outcome["worst_case"],dict(false_accept=0,false_reject=8))
        self.assertIsNone(outcome["finding"]["candidate"])
        self.assertFalse(outcome["release"])
        self.assertEqual(len(outcome["questions"]),4)
        for question in outcome["questions"]:
            self.assertFalse(question["write"])
            self.assertEqual((question["passed"],question["missed"]),("initial","recovering"))
            self.assertNotIn("service_ns",question["hold"])

    def test_reject_modified_evidence(self):
        for kind in ("future","epoch","route","report","elapsed","bound","condition","rate","job"):
            with self.subTest(kind=kind),self.assertRaises(ValueError):
                d = load()
                t = d["trials"][1]
                event = t["events"][2]
                if kind=="epoch":
                    event["signal"]["epoch"]=2
                if kind=="future":
                    event["signal"]["at_ns"]=event["at"]+1
                if kind=="route":
                    event["signal"]["route"]="west"
                if kind=="report":
                    event["signal"]["ns_per_16k"]=event["service_ns"]
                if kind=="elapsed":
                    event["link"]["response"][-1]=event["at"]
                if kind=="bound":
                    event["estimate"]=36_000_000
                if kind=="condition":
                    d["design"]="service-budget-v1"
                if kind=="rate":
                    event["service_ns"]=0
                if kind=="job":
                    t["meter"][-1]["owner"]="unknown"
                audit(d,SHA)
