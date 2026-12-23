from unittest import TestCase
import control
from directory import verified_trials


class TrialRegistry(TestCase):
    def test_distinct_reproduction_points(self):
        lock = control.read()
        links = verified_trials(lock)
        self.assertEqual(set(links),{"ascend-serving","ray-ascend"})
        for name,link in links.items():
            row = lock["verified_trials"][name]
            self.assertIn(row["commit"],link)
            self.assertIn(str(row["run"]),link)
            self.assertNotEqual(row["commit"],lock["repositories"][name]["commit"])

    def test_mixed_revision(self):
        for key in ("commit","sha256"):
            lock = control.read()
            lock["verified_trials"]["ascend-serving"][key] = lock["verified_trials"]["ray-ascend"][key]
            with self.assertRaises(ValueError):
                verified_trials(lock)
