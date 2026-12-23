import unittest

from engine_archive import PATH_RUN,RESTART_RUN,IDLE_RUN,paths,replay,restarts,idle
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

    def test_idle_traffic_still_counts_against_the_original_deadline(self):
        report = replay(IDLE_RUN,idle)
        self.assertEqual(report["exposure"],128)
        self.assertEqual(report["carryover"],2)
        self.assertEqual(report["paired"]["serve/timer"]["active"],32)
        self.assertEqual(report["paired"]["wait/timer"]["during"],0)
        for trigger in ("arrival","timer"):
            for mode in ("serve","wait"):
                cells = [r for site in report["sites"].values() for name,values in site.items()
                         if name.endswith(mode+"@"+trigger) for r in values.values()]
                self.assertEqual(sum(r["switch_over"] for r in cells),32)
                self.assertEqual(sum(r["before_traffic"] for r in cells),32 if trigger=="timer" else 0)
                if mode=="serve":
                    self.assertEqual(sum(r["priority"] for r in cells),0)
        self.assertTrue(all(x["status"]=="reject" for x in report["decisions"].values()))
