import hashlib
import json
from pathlib import Path
import unittest
from resume_review import audit

SHA="b6d5fc7610a6eb4b57d5ca8590e606e54bb588b6"
HASHES={"lease":"7c34802cbd10c9412c8cff374cc3a4a73939d49321e507347d5ad76a3683f5d9","resume":"e77525e2b662a18ce20698bf2cf82125471d9f384992d970d89fe31171c8a279"}


def load(name):
    raw=Path(__file__).with_name("examples").joinpath(f"{name}-51271402109.json").read_bytes()
    if hashlib.sha256(raw).hexdigest()!=HASHES[name]:
        raise ValueError("archive changed")
    return json.loads(raw)


class RecoveryReview(unittest.TestCase):
    def test_held(self):
        self.assertEqual(audit(load("resume"),load("lease"),SHA),
            dict(baseline_false_accept=12,candidate_false_accept=0,extra_state_holds=3,release=False))

    def test_reject(self):
        for case in ("source","resume","policy","release","clock","missing","allowed"):
            with self.subTest(case=case),self.assertRaises(ValueError):
                d=load("resume")
                if case=="source":
                    d["inputs"][0]=d["inputs"][1]
                if case=="resume":
                    d["held"][1]["resumed"]=d["held"][1]["expected"]
                if case=="policy":
                    d["decision"]["candidate"].pop()
                if case=="release":
                    d["release"]=True
                if case=="clock":
                    d["held"][0]["step"]+=1
                if case=="missing":
                    d["held"].pop()
                if case=="allowed":
                    d["held"][1]["allowed"]=True
                audit(d,load("lease"),SHA)
