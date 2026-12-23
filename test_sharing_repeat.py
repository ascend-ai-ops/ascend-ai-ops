from unittest import TestCase

from sharing_repeat import audit,holdout,load
import watch_evidence as watch


class FreshEvidence(TestCase):
    def test_replicate(self):
        first,second = load(),holdout()
        result = audit(first,second)
        self.assertEqual(result["selected"],"both")
        self.assertFalse(result["release"])
        self.assertEqual(result["first"]["both"]["clear"],16)
        second["samples"]["A"]["seed"] = first["samples"]["A"]["seed"]
        self.assertRaises(ValueError,audit,first,second)

    def test_offline_replay(self):
        d = watch.load()
        report = watch.replay(d)
        self.assertEqual((report["scrapes"],report["opened"],report["drained"]),(24,8,8))
        self.assertFalse(report["release"])
        d["result"]["events"][2]["receipt"]["epoch"] += 1
        self.assertRaises(ValueError,watch.replay,d)
        self.assertRaises(ValueError,watch.audit,d["result"],d["sha"],d["key"])

    def test_dashboard_mismatch(self):
        d = watch.load()
        d["result"]["events"][0]["gauges"][0].pop()
        self.assertRaises(ValueError,watch.audit,d["result"],d["sha"],d["key"])
