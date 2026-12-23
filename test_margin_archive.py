from hashlib import sha256
import json
from pathlib import Path
import unittest

from margin_plan import seal
from margin_review import audit

RUN = "51286749941"
SHA = "9f27bc2d4a11c631a886bc3bd35cc4f7ec7c079a"
HASHES = {"link-seal":"c7ad3141c763dabca53dce913fc30dddaa590ded1ec5892d86b09988bb093d93","held-link-a":"e4137a7803dc7260d6b977da14ce82e234923cf861486b19ab4486139a09ee26","held-link-b":"69081ce26e8916000859047e39360ea2a24d4b50ed4ab518f2129bcc67689bad"}


def load():
    raw = {}
    for name,checksum in HASHES.items():
        payload = Path(__file__).with_name("examples").joinpath(f"{name}-{RUN}.json").read_bytes()
        if sha256(payload).hexdigest()!=checksum:
            raise ValueError("modified margin archive")
        raw[name] = payload
    return raw["link-seal"],{tag:json.loads(raw["held-link-"+tag]) for tag in "ab"}


class MarginRecords(unittest.TestCase):
    def test_calibration(self):
        raw,samples = load()
        self.assertEqual(json.loads(raw),seal(SHA,RUN))
        report = audit(raw,samples,SHA,RUN)
        self.assertFalse(report["release"])
        for result in report["results"].values():
            self.assertEqual(result["normal-original"]["data_packets"],170)
            self.assertEqual(result["normal-candidate"]["data_packets"],110)
            self.assertEqual(result["normal-candidate"]["study_misses"],0)
            self.assertEqual(result["stress-original"]["study_misses"],0)
            self.assertGreater(result["stress-candidate"]["study_misses"],0)
            self.assertEqual(result["rollback-stress"]["study_misses"],0)
        self.assertTrue(report["method_veto"])
        self.assertEqual(report["rollback_runs"],2)
        self.assertTrue(report["rollback_met"])

    def test_not_replayable(self):
        for case in ("extra","pressure","evidence","budget","trigger","stamp","claim","record","order","fallback"):
            with self.subTest(case=case),self.assertRaises(ValueError):
                raw,samples = load()
                rows=samples["a"]["trials"]
                if case=="extra":
                    rows.append(rows[0])
                if case=="pressure":
                    rows[2]["alarm_service_ns"]=2_000_000
                if case=="evidence":
                    rows[2]["events"][0]["link"]["received"][0][3]-=100_000_000
                if case=="budget":
                    raw=json.dumps(dict(json.loads(raw),study_ms=250)).encode()
                if case=="trigger":
                    samples["a"]["rejected"]=[]
                if case=="stamp":
                    samples["b"]["seed"]=samples["a"]["seed"]
                if case=="claim":
                    samples["a"]["release"]=True
                if case=="record":
                    rows[2]["meter"].pop()
                if case=="order":
                    rows.reverse()
                if case=="fallback":
                    rows.pop()
                audit(raw,samples,SHA,RUN)
