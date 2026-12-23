import unittest

from engine_archive import PATH_RUN,RESTART_RUN,paths,replay,restarts
from engine_review import audit
from slot_archive import archived


class EngineEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.first = replay(PATH_RUN,paths)

    def test_deployment_does_not_follow_aggregate(self):
        data = self.first
        self.assertEqual(data["exposure"],128)
        self.assertFalse(data["release"])
        self.assertEqual(data["decisions"]["decoder-ort"]["status"],"review")
        self.assertIn("b/burst/service",data["decisions"]["decoder-switch"]["reasons"])
        self.assertEqual(data["decisions"]["joint-ort"]["status"],"reject")
        self.assertEqual(sum(x["count"] for x in data["recovery"].values()),64)

    def test_modified_command_and_probe_are_rejected(self):
        fixed,a,_,_ = archived(*PATH_RUN,review=paths)
        row = next(x for x in a["rows"][0]["trials"] if x["changes"])
        actual = row["calls"][0][9]
        row["calls"][0][9] = "0"*64
        with self.assertRaisesRegex(ValueError,"incorrect command"):
            audit(a,fixed,"a")
        row["calls"][0][9] = actual
        row["changes"][1][-1] = row["changes"][0][-1]
        with self.assertRaisesRegex(ValueError,"probe evidence"):
            audit(a,fixed,"a")

    def test_real_controller_exit_before_and_after_commit(self):
        report = replay(RESTART_RUN,restarts)
        self.assertEqual(report["windows"],128)
        self.assertFalse(report["release"])
        for key,r in report["recovery"].items():
            self.assertEqual(r["count"],16)
            self.assertEqual(r["readbacks"],16 if key.endswith("@after") else 0)
        affected = report["sites"]["b"]["decoder-replace@before"]["burst"]
        self.assertEqual(affected["priority"],2)
        self.assertGreater(affected["max_switch"],100_000_000)
        self.assertLess(affected["max_restore"],100_000_000)
