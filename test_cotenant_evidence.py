from unittest import TestCase

from cotenant_evidence import REV,load,replay,summary
from cotenant_review import review
from cut_review import fingerprint


class ResidentArchive(TestCase):
    def reject(self,d,reason):
        self.assertRaisesRegex(ValueError,reason,review,d["early"],d["later"],REV,d["key"])

    def test_summary(self):
        report = summary(load())
        self.assertFalse(report["release"])
        self.assertEqual(report["feasible"],9)
        for m,n in report["scores"].items():
            self.assertEqual(n["accepted"],n["good"]+n["wrong"])
            self.assertEqual(n["wrong"]+n["missed"],len(report["errors"][m]["cases"]))
            self.assertEqual(n["good"],report["scores"]["home"]["good"]+n["saved"]-n["harmed"])

    def test_wrong_resident_slot(self):
        d = load()
        stage = d["later"]["A"]
        stage["pools"]["apart"][0]["resident"]["cpus"] = stage["masks"]["apart"]
        self.assertRaisesRegex(ValueError,"changed tenant archive",replay,d)
        self.reject(d,"wrong reservation")

    def test_different_window(self):
        d = load()
        d["later"]["A"]["pools"]["shared"][0]["resident"]["runs"][0]["start"] += 1
        self.reject(d,"unpaired training window")

    def test_relabelled_role(self):
        d = load()
        d["later"]["A"]["pools"]["shared"][1]["resident"]["key"] = "another"
        self.reject(d,"wrong reservation")

    def test_after_the_fact_placement(self):
        d = load()
        t = d["early"]["A"]
        t["proposal"]["protected"]["joint"] = "unavailable"
        d["later"]["A"]["sealed"] = fingerprint(t)
        self.reject(d,"unsealed choice")

    def test_expired_forecast(self):
        d = load()
        d["later"]["A"]["pools"]["shared"][-1]["closed"] += 500_000_000_000
        self.reject(d,"stale or changed allocation")
