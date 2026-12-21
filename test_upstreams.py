"""Offline regression of real public snapshots and simulated branch changes."""
import json
import subprocess
import sys
import unittest

import control
import upstreams as u


def cli(*args):
    return json.loads(subprocess.check_output(
        [sys.executable, "-B", str(control.ROOT / "control.py"), *args], cwd=control.ROOT))


class PublicSources(unittest.TestCase):
    def setUp(self):
        self.rows = u.catalog()

    def test_identity_and_scope(self):
        inventory = cli("--inventory")
        self.assertEqual(inventory["public_sources"], self.rows)
        self.assertEqual({k: sum(p["track"] == k for p in self.rows.values())
                          for k in [u.OPERATIONS, u.TUNING]}, {"operations": 17, "optimization": 17})
        self.assertFalse(set(self.rows) & set(inventory["repositories"]))
        for name in self.rows:
            plan = u.impact(self.rows, [name])
            self.assertFalse(plan["release"] or plan["auto_upgrade"])
        for name in (u.SGL, u.VLLM, u.NPU):
            self.assertEqual(len(self.rows[name]["paths"]), 2)

    def test_broken_pins_and_edges(self):
        for key, value in [("commit", "main"), ("id", 12), ("track", "team"),
                           ("review", [u.PROM]), ("review", ["unknown/remote"])]:
            data = control.read("upstreams.lock.json")
            data["repositories"][u.PROM][key] = value
            with self.assertRaises(ValueError):
                u.catalog(data)

    def test_telemetry_does_not_launch_engines(self):
        p = cli("--upstream", u.PROM)
        self.assertEqual(p["retest"], [])
        self.assertFalse(p["public_plan"]["review"]["optimization"])
        self.assertEqual(set(p["public_plan"]["review"]["operations"]),
                         {u.PROM, u.GRAF, "prometheus/alertmanager"})

    def test_npu_paths(self):
        result = cli("--upstream", "sgl-project/sgl-kernel-npu", "--chip", "ascend", "--task", "prefill")
        self.assertIn("sglang-npu", result["review_only"])
        self.assertEqual(result["blocked_by_pause"], ["inference-rsi", "service-replay"])
        self.assertIn("ttft-p95", result["public_plan"]["checks"])
        self.assertNotIn(u.VLLM, result["public_plan"]["review"]["optimization"])

    def test_backend_selection(self):
        for chip, repo in [("cuda", "NVIDIA/cutlass"), ("rocm", "ROCm/aiter"), ("cpu", "uxlfoundation/oneDNN")]:
            plan = u.impact(self.rows, [repo], chip, "decode")
            self.assertNotIn(u.NPU, plan["review"]["optimization"])
            self.assertNotIn("vllm-ascend", plan["team_reviews"])
        with self.assertRaises(ValueError):
            u.impact(self.rows, ["ROCm/aiter"], "ascend", "moe")
        with self.assertRaises(ValueError):
            u.impact(self.rows, ["not/approved"])

    def test_diff_replay_does_not_promote(self):
        args = ["--comparison", "examples/vllm-review.json", "--task", "decode"]
        result = cli(*args, "--chip", "ascend")
        self.assertEqual(result["team_engine_evidence"]["dispatch_evidence"], "blocked_rebuild_fixture")
        self.assertFalse(result["release"])
        self.assertEqual(result["changed_repositories"], [u.VLLM])
        self.assertNotIn("expert-routing", result["public_plan"]["file_review"]["additional_checks"])
        cuda = cli(*args, "--chip", "cuda")["public_plan"]["file_review"]
        self.assertIn("expert-routing", cuda["additional_checks"])
        self.assertEqual(len(cuda["groups"]["test-only"]), 2)
        self.assertEqual(len(cuda["groups"]["shared-or-unknown"]), 3)
        self.assertFalse(cuda["release"])

    def test_wrong_base_or_empty_diff(self):
        record = control.read("examples/vllm-review.json")
        for bad in [dict(base="f"*40), dict(head=record["base"]), dict(ahead=True),
                    dict(files=["../oops"]), dict(files=[]), dict(repository=u.SGL)]:
            with self.assertRaises(ValueError):
                u.comparison(self.rows, {**record, **bad})

    def test_remote_drift_outage_and_transferred_name(self):
        pin = self.rows[u.PROM]
        def fetch(path):
            self.assertEqual(path, f"/repositories/{pin['id']}/git/ref/heads/main")
            return dict(ref="refs/heads/main", url=f"https://api.github.com/repos/{u.PROM}/git/refs/heads/main",
                        object=dict(type="commit", sha="b"*40))
        observed = u.observe(self.rows, [u.PROM], fetch)
        self.assertIn(u.GRAF, observed["review"]["review"]["operations"])
        self.assertEqual(self.rows, u.catalog())
        for fn in (lambda p: dict(fetch(p), url="https://example.com/other"), lambda _: {}):
            self.assertEqual(u.observe(self.rows, [u.PROM], fn)["unresolved"], [u.PROM])
        with self.assertRaises(ValueError):
            u.observe(self.rows, ["inference-rsi"], lambda _: self.fail("unexpected request"))
