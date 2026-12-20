import unittest
from control import check, extract, plan, read


class Integration(unittest.TestCase):
    def setUp(self):
        self.lock = read()
        self.e = read("examples/ray-cpu.json")

    def test_scope(self):
        check(self.lock, self.e)
        result = plan(self.lock)
        self.assertFalse(result["release"])
        self.assertIn("paused", result["cross_repo"])
        self.assertEqual(result["retest"][-1], "service-replay")

    def test_one_engine(self):
        self.assertEqual(plan(self.lock, "sglang-npu")["retest"],
                         ["sglang-npu", "inference-rsi", "service-replay"])

    def test_hccl(self):
        tasks = plan(self.lock, "hccl")["retest"]
        self.assertTrue({"agentrl", "vllm-ascend", "sglang-npu", "ray-ascend"} <= set(tasks))
        self.assertNotIn("driver-firmware", tasks)

    def test_unblock_by_manifest_is_forbidden(self):
        self.lock["repositories"]["inference-rsi"]["state"] = "active"
        with self.assertRaises(ValueError):
            plan(self.lock)

    def test_bad_graph(self):
        for dep in ["absent", "ray-ascend"]:
            self.lock["ascend_target"]["device"] = [dep]
            with self.assertRaises(ValueError):
                plan(self.lock)

    def test_wrong_artifact(self):
        with self.assertRaises(ValueError):
            extract(self.lock, b"invalid")

    def test_mixed_evidence(self):
        for key, value in [("commit", "0"*40), ("versions", {}), ("nodes", 1),
                           ("success", 31), ("returned", False), ("stale_rejected", False),
                           ("shadow", "accept"), ("promote", True), ("score", 1)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                check(self.lock, dict(self.e, **{key: value}))

    def test_unequal_calls(self):
        self.e["totals"]["fresh_first"]["calls"] += 1
        with self.assertRaises(ValueError):
            check(self.lock, self.e)
