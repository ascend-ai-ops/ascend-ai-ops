from unittest import TestCase

from attention_evidence import REV,load,replay,summary
from attention_review import review
from cut_review import fingerprint


class CompiledEvidence(TestCase):
    def test_outcome(self):
        s = summary(load())
        self.assertFalse(s["release"])
        e = s["held"]["engines"]
        self.assertEqual((e["last"]["timely"],e["table"]["timely"],s["eligible"]),(2517,2871,13))
        self.assertGreater(e["table"]["graph_bytes"],e["last"]["graph_bytes"])
        self.assertEqual(s["held"]["veto"],{"learning":1,"deadline":1,"floor":1})
        self.assertEqual(s["held"]["at_least_ten"],16)
        for m in ("plain","reserve"):
            errors = s["details"]["errors"][m]
            self.assertEqual(len(errors),4)
            self.assertEqual(sum(bool(r["alternatives"]) for r in errors),2)
            c = s["scores"][m]
            self.assertEqual(c["good"]+c["wrong"],c["accepted"])
            self.assertEqual(sum(r[m]["wrong"] for r in s["policies"].values()),c["wrong"])

    def reject(self,d,reason):
        self.assertRaisesRegex(ValueError,reason,review,d["early"],d["later"],REV,d["key"])

    def test_new_weights(self):
        d = load()
        d["later"]["A"]["trials"][0]["receipt"]["compile"]["source"] = "0"*64
        self.assertRaisesRegex(ValueError,"different engine archive",replay,d)
        self.reject(d,"different weights")

    def test_graph_replacement(self):
        d = load()
        d["later"]["A"]["trials"][0]["receipt"]["compile"]["graph"] = "0"*64
        self.reject(d,"different target")

    def test_forged_recommendation(self):
        d = load()
        t = d["early"]["A"]
        t["proposal"]["fifo"]["plain"] = "invalid"
        d["later"]["A"]["sealed"] = fingerprint(t)
        self.reject(d,"changed recommendation")

    def test_early_target(self):
        d = load()
        d["later"]["A"]["sampled_ns"] = d["early"]["A"]["issued_ns"]
        self.reject(d,"late or unsealed")

    def test_wrong_implementation(self):
        d = load()
        d["later"]["A"]["trials"].reverse()
        self.reject(d,"compile or order")
