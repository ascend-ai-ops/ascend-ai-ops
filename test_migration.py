from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from unittest import TestCase
from migration_review import review
from migration_pair import score

BASE = ("d033a09d957b7393a91b039a4cf77abdcf59046d","51411099266-1")


def original():
    raw = Path(__file__).with_name("examples").joinpath("migration-51411099266.json").read_bytes()
    if sha256(raw).hexdigest()!="daf10520e8a32c2b072dea468055d19abee867ed4d051a52813f0adfcc75cfce":
        raise ValueError("changed baseline")
    return json.loads(raw)


class Migration(TestCase):
    def test_transfer_by_mode(self):
        summary = review(original(),*BASE)
        self.assertEqual(summary["resumed"],dict(b=["fixed"],c=["fixed"]))
        self.assertFalse(summary["release"])

    def test_reject_wrong_transfer(self):
        for defect in ("mode","missing","resume","admit","stale","window","adam","different_init"):
            reports = original()
            target = reports["b"]
            fixed = target["resumed"]["fixed"]
            if defect=="mode":
                fixed["mode"] = "native"
            if defect=="missing":
                target["resumed"].clear()
            if defect=="resume":
                fixed["rows"][-1]["rng"] = "0"*64
            if defect=="admit":
                target["gate"]["inputs"]["native"]["allowed"] = True
            if defect=="stale":
                target["trials"]["portable"][0]["run"] = "old"
            if defect=="window":
                fixed["container_ns"] = 1
            if defect=="adam":
                for trial in target["trials"]["fixed"]:
                    trial["rows"][0]["adam"] = "0"*64
            if defect=="different_init":
                fixed["digest"] = reports["source"]["trials"]["native"][0]["digest"]
            with self.subTest(defect=defect),self.assertRaises(ValueError):
                review(reports,*BASE)

    def test_paired_acceptance_rule(self):
        baseline = original()["b"]["resumed"]["fixed"]
        trials = [dict(method=m,rows=deepcopy(baseline["rows"]),loaded=[3,3],elapsed=[t,t])
                  for m,t in [("full",100),("direct",80),("direct",80),("full",100),
                              ("direct",80),("full",100),("full",100),("direct",110)]]
        denied = dict(reset="restore mismatch: adam",rate="restore mismatch: adam",rng="restore mismatch: rng")
        baseline["comparison"] = dict(trials=trials,denied=denied)
        self.assertTrue(score(baseline)["qualifies"])
        trials[-1]["elapsed"][1] += 1
        self.assertFalse(score(baseline)["qualifies"])
        trials[-1]["rows"][-1]["adam"] = "0"*64
        with self.assertRaises(ValueError):
            score(baseline)
