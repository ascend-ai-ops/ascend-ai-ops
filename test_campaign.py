import unittest
from dataclasses import replace

from campaign import Pool, Trial, admit, ceiling, demo


class CampaignTest(unittest.TestCase):
    def setUp(self):
        self.seq = [Pool(i*300, "east", "npu-a", "mesh", "m1/bf16/tp2",
                         "decode+train", 10, 8, 100, 2400) for i in range(7)]

    def test_admission(self):
        self.assertEqual(admit(self.seq, 1800, Trial())["slots"], 2)
        self.assertEqual(demo(False)["mode"], "schedule")
        self.assertIsNone(demo(False)["offline_review"]["proposed"])
        self.assertFalse(demo(True)["offline_review"]["auto_promote"])

    def test_loss_of_stability(self):
        for changes in (dict(chip="gpu"), dict(topology="ring"), dict(workload="prefill"),
                        dict(deployment="m2"), dict(link_gbps=70), dict(reserved=9),
                        dict(lease_until=2000), dict(isolated=False), dict(slots=11)):
            rows = self.seq[:-1] + [replace(self.seq[-1], **changes)]
            result = admit(rows, 1800, Trial(), active=True)
            self.assertEqual((result["mode"], result["drain"], result["slots"]),
                             ("schedule", True, 0))

    def test_fail_closed(self):
        for rows in ([], self.seq[:-2], self.seq[::-1],
                     [replace(self.seq[-1], healthy=False)],
                     [replace(self.seq[-1], authorized=False)]):
            self.assertEqual(admit(rows, 1800, Trial())["mode"], "hold")
        self.assertEqual(admit(self.seq[1:], 1800, Trial())["mode"], "schedule")
        self.assertEqual(admit(self.seq[:3]+self.seq[4:], 1800, Trial())["mode"], "schedule")

    def test_roof(self):
        self.assertEqual(ceiling(1e12, 1e11, 8, 1e9, 1e6, 1e7, 50),
                         dict(binding="fabric", units_s=100, fraction=0.5))
        self.assertEqual(ceiling(1e12, 1e11, 0, 1e9, 1e9, 0, 50)["binding"], "memory")
        self.assertEqual(ceiling(1e12, 1e11, 0, 1e9, 1e6, 0, 50)["binding"], "compute")
        with self.assertRaises(ValueError):
            ceiling(1e12, 1e11, 8, 1e9, 1e6, 1e7, 101)

    def test_target_depends_on_task_and_measured_bandwidth(self):
        from campaign import targets
        profile = dict(flops_s=1e12, memory_Bps=1e11, flops=1e9,
                       memory_bytes=1e6, link_bytes=1e8, measured=50)
        for task, action in [("train", "collective_bucket"), ("decode", "tp_placement")]:
            plan = targets(self.seq, 1800, Trial(), task, profile)
            self.assertEqual(plan["actions"], [action])
        faster = [replace(s, link_gbps=1000) for s in self.seq]
        self.assertEqual(targets(faster, 1800, Trial(), "train", profile)["actions"],
                         ["fused_optimizer"])
        self.assertNotIn("roof", targets(self.seq[1:], 1800, Trial(), "train", {}))

    def test_no_experiment_without_lease(self):
        from engine_lab import run
        self.assertEqual(run(self.seq[1:], Trial(), 1800)["trials"], [])
