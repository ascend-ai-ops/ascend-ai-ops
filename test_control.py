import unittest
from control import candidate, check, extract, plan, read, training_transport


class Integration(unittest.TestCase):
    def setUp(self):
        self.lock = read()
        self.e = read("examples/ray-cpu.json")

    def test_wrong_trajectory(self):
        record = read("examples/trajectory-candidate.json")
        self.assertNotEqual(candidate(self.lock, record)["cpu"], self.lock["cpu"])
        self.assertEqual(self.lock, read())
        for key, value in [("index_sha256", "f" * 64), ("batches", 15), ("bytes", 0)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                transfer = dict(record["summary"]["transport"], **{key: value})
                candidate(self.lock, dict(record, summary=dict(record["summary"], transport=transfer)))

    def test_join_receipts(self):
        rows = [{"task": f"train-{i}", "attempt": 2 if i == 0 else 1, "version": i + 1,
                 "bytes": 100, "sha256": f"{i:064x}"} for i in range(16)]
        leases = [dict(task=b["task"], attempt=b["attempt"], status="returned") for b in rows]
        seq = {"transport": {"schema": "cpu-trajectory/v1", "batches": rows},
               "harness": {"leases": leases}, "reinforced": {"version": 17}}
        self.assertEqual(training_transport(seq)["bytes"], 1600)
        for key, val in [("attempt", 1), ("version", True), ("task", "held"),
                         ("sha256", rows[1]["sha256"]), ("raw", "unexpected")]:
            old = rows[0]
            rows[0] = dict(old, **{key: val})
            with self.subTest(key=key), self.assertRaises(ValueError):
                training_transport(seq)
            rows[0] = old
        leases[0]["status"] = "expired"
        with self.assertRaises(ValueError):
            training_transport(seq)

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
