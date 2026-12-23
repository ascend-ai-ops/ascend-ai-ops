from unittest import TestCase

from learning_evidence import REV,evidence,load,replay,summarize
from learning_review import review


class PairedCapacity(TestCase):
    def test_capacity_cannot_promote(self):
        result = replay(load())
        self.assertFalse(result["release"])
        counts = summarize(result)["totals"]
        self.assertEqual(counts["pairs"],32)
        self.assertEqual(counts["alone"]-counts["false_accept"]+counts["false_reject"],counts["joint"])
        self.assertEqual((counts["alone"],counts["mixed"],counts["joint"],counts["protected"]),
                         (24,24,10,1061))

    def test_throttling_alone_does_not_separate_hosts(self):
        hosts = evidence(load())["hosts"]
        self.assertEqual(sum(h["throttled"] for h in hosts.values()),32)
        self.assertEqual([hosts[g]["false_accept"] for g in "ABCD"],[0,7,7,0])
        self.assertLess(hosts["A"]["median_wait_ns"],hosts["B"]["median_wait_ns"])

    def test_observer_rejects_wrong_placement(self):
        d = load()
        d["samples"]["A"]["trials"][0]["receipt"]["runs"][1]["training"]["train_mask"]["nice"] = 1
        self.assertRaisesRegex(ValueError,"different calibration",replay,d)
        self.assertRaisesRegex(ValueError,"different main thread",review,d["samples"],REV,d["key"])

    def test_only_training_must_have_empty_arrivals(self):
        d = load()
        d["samples"]["A"]["trials"][0]["receipt"]["runs"][0]["records"] = [[1,2,3,[]]]
        self.assertRaisesRegex(ValueError,"unexpected inference",review,d["samples"],REV,d["key"])
