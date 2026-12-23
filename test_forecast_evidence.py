from unittest import TestCase

from cut_review import fingerprint
import forecast_evidence as archive
from forecast_review import compare
import site_fit_evidence as cluster


class LiveEvidence(TestCase):
    def test_cluster_roles_and_bad_lease(self):
        d = cluster.load()
        cluster.check(d)
        d["harness"]["leases"][0]["status"] = "returned"
        self.assertRaisesRegex(ValueError,"lease order",cluster.check,d)
        d = cluster.load()
        d["site"]["checks"]["ray"]["workload_fixture"]["revoked"]["placement"] = {"learner":"a"}
        self.assertRaisesRegex(ValueError,"unexpected site advice",cluster.check,d)

    def test_calibration(self):
        result = archive.replay(archive.load())
        s = archive.summary(result)
        self.assertEqual(s["totals"],result["totals"])
        self.assertFalse(result["release"])
        self.assertEqual(s["totals"]["joint"]["met"]+s["totals"]["joint"]["missed"],s["feasible"])
        self.assertEqual((s["feasible"],s["totals"]["solo"]["wrong"],s["totals"]["joint"]["wrong"],
                          s["totals"]["joint"]["missed"]),(7,9,1,0))

    def test_failure_after_two_clear_windows(self):
        d = archive.load()
        result = archive.replay(d)
        self.assertFalse(archive.renewal(result["hosts"])["changed"])
        trace = archive.investigate(d,result)
        self.assertEqual([t["timely"] for t in trace],[180,180,138])
        self.assertTrue(all(t["steps"]>=100 for t in trace))
        self.assertGreater(trace[2]["wait_ns"],trace[1]["wait_ns"])
        self.assertGreater(trace[2]["work_ns"],trace[1]["work_ns"])

    def test_target_must_follow_forecast(self):
        d = archive.load()
        future = d["later"]["A"]["draws"][0]
        future["sampled_ns"] = d["early"]["A"]["forecast"]["issued_ns"]
        self.assertRaisesRegex(ValueError,"different forecast archive",archive.replay,d)
        self.assertRaisesRegex(ValueError,"out-of-order",compare,d["early"],d["later"],d["rev"],d["key"])

    def test_topology_change_cannot_reuse_a_decision(self):
        d = archive.load()
        d["later"]["A"]["draws"][0]["topology"]["model"] = "changed"
        self.assertRaisesRegex(ValueError,"changed workload or resources",compare,
                               d["early"],d["later"],d["rev"],d["key"])

    def test_changes_after_prediction(self):
        d = archive.load()
        t = d["early"]["A"]
        t["forecast"]["arms"]["fifo"]["sample"]["steps"] += 1
        d["later"]["A"]["sealed"] = fingerprint(t)
        self.assertRaisesRegex(ValueError,"inconsistent forecast",compare,d["early"],d["later"],d["rev"],d["key"])
