"""Offline fixtures. No access to GitHub, checkout or execution of a child."""
import copy
import json
import subprocess
import sys
import unittest

import control
import portfolio
import watch
import sandbox_link


class PortfolioTest(unittest.TestCase):
    def setUp(self):
        self.lock = control.read()
        self.repos = self.lock["repositories"]

    def test_all_pins(self):
        result = portfolio.inventory(self.lock)
        self.assertEqual(len(result), 7)
        self.assertNotIn("source", result["inference-rsi"])
        for name, row in result.items():
            if name != "inference-rsi":
                self.assertTrue(row["source"].endswith("/" + name + "/tree/" + row["commit"]))
        self.assertEqual(set(control.plan(self.lock)["evidence"]), set(portfolio.CORE))

    def test_companions_cannot_promote_themselves(self):
        for key, value in (("github_id", 1346331585), ("branch", "next"), ("state", "cpu-only"),
                           ("commit", "a123"), ("commit", "0" * 40), ("run", 1234),
                           ("workflow", "publish.yml")):
            lock = copy.deepcopy(self.lock)
            lock["repositories"]["RSI-Harness"][key] = value
            with self.subTest(field=key), self.assertRaises(ValueError):
                control.plan(lock)
        self.repos["vllm-ascend"]["upstream"] = "unrelated/repo"
        with self.assertRaises(ValueError):
            control.plan(self.lock)

    def test_multiple_sources_union_and_pause(self):
        result = control.plan(self.lock, repositories=["ray-ascend", "vllm-ascend", "vllm-ascend"])
        self.assertEqual(result["changed_repositories"], ["ray-ascend", "vllm-ascend"])
        self.assertEqual(set(result["review_only"]), {"ray-ascend", "vllm-ascend", "sglang-npu", "mindspeed-rl", "agentrl", "serving"})
        self.assertEqual(result["blocked_by_pause"], ["inference-rsi", "service-replay"])
        self.assertEqual(len(result["retest"]), 8)
        self.assertFalse(result["release"])

    def test_cli_inventory_with_harness(self):
        result = json.loads(subprocess.check_output([
            sys.executable, "-B", str(control.ROOT / "control.py"), "--inventory",
            "--repo", "RSI-Harness", "--repo", "vllm-ascend-dispatch-ab"]))
        self.assertIn("agentrl", result["review_only"])
        self.assertNotIn("inference-rsi", result["review_only"])
        self.assertEqual(len(result["repositories"]), 7)

    def test_sandbox_supplier_review(self):
        result = control.plan(self.lock, repositories=["RSI-Infra"])
        self.assertEqual(result["repository_reviews"], ["RSI-Harness", "RSI-Infra"])
        self.assertIn("sandbox", result["review_only"])
        self.assertIn("agentrl", result["review_only"])
        self.assertFalse(result["release"])

    def test_package_link(self):
        link = sandbox_link.evidence(self.repos)
        recipe = ('PLATFORM_ZIP=' + link["package"] + '\nPLATFORM_URL="https://media.githubusercontent.com/'
                  'media/lsjfy-open-com/RSI-Infra/main/$PLATFORM_ZIP"\nPLATFORM_SHA256=' + link["sha256"])
        pointer = ("version https://git-lfs.github.com/spec/v1\noid sha256:" +
                   link["sha256"] + "\nsize 479022\n")
        sandbox_link.compare(link, recipe, pointer)
        for bad, data in [(recipe + "\nPLATFORM_ZIP=next", pointer),
                          (recipe.replace("/main/", "/test/"), pointer),
                          (recipe, pointer.replace(link["sha256"], "0"*64)),
                          (recipe, pointer.replace("479022", "0"))]:
            with self.assertRaises(ValueError):
                sandbox_link.compare(link, bad, data)
        for name in sandbox_link.PINS:
            altered = copy.deepcopy(self.repos)
            altered[name]["commit"] = "f"*40
            with self.assertRaises(ValueError):
                sandbox_link.evidence(altered)

    def test_pause_propagation_cannot_be_removed(self):
        self.lock["ascend_target"]["service-replay"].remove("inference-rsi")
        with self.assertRaises(ValueError):
            control.plan(self.lock)

    def test_unknown_or_mutated_set(self):
        with self.assertRaises(ValueError):
            control.plan(self.lock, repositories=["someone/RSI-Harness"])
        with self.assertRaises(ValueError):
            control.plan(self.lock, "hccl", repositories=["RSI-Harness"])
        del self.repos["RSI-Infra"]
        with self.assertRaises(ValueError):
            control.plan(self.lock)

    def test_review_overlay_preserves_all_pins(self):
        record = control.read("examples/batching-candidate.json")
        updated = control.batching_candidate(self.lock, record)
        for name in portfolio.COMPANIONS:
            self.assertEqual(updated["repositories"][name], self.repos[name])
        self.assertFalse(control.plan(updated)["release"])

    def fetch(self, path):
        name = path.split("/")[3]
        pin = self.repos[name]
        if path.endswith("/git/ref/heads/main"):
            return dict(ref="refs/heads/main", object=dict(type="commit", sha=pin["commit"]))
        if "/git/trees/" in path:
            return dict(truncated=False, tree=[{"path": "README.md"}])
        info = dict(id=pin["github_id"], full_name=portfolio.OWNER + "/" + name, visibility="public",
                    default_branch="main", archived=False, disabled=False, fork="upstream" in pin)
        if info["fork"]:
            info["parent"] = dict(full_name=pin["upstream"])
        return info

    def test_only_public_companions(self):
        result = watch.audit(self.lock, fetch=self.fetch)
        self.assertFalse(result["unresolved"])
        self.assertIsNone(result["review"])
        self.assertEqual(set(result["repositories"]), set(portfolio.COMPANIONS))
        for name in [*portfolio.CORE, "../elsewhere"]:
            with self.assertRaises(ValueError):
                watch.audit(self.lock, [name], lambda _: self.fail("unexpected request"))

    def test_read_only_drift(self):
        def drift(path):
            data = self.fetch(path)
            if "/git/ref/" in path:
                data["object"]["sha"] = "a" * 40
            return data
        report = watch.audit(self.lock, ["vllm-ascend"], drift)
        self.assertEqual(report["review"]["review_only"], ["vllm-ascend", "serving"])
        self.assertEqual(self.lock, control.read())

    def test_pause_incomplete_and_redirect(self):
        for field, value, status in [
            ("tree", [{"path": "PAUSE"}], "paused"), ("truncated", True, "unknown"),
            ("tree", [], "unknown"), ("id", 5, "identity-or-policy-change"),
            ("default_branch", "other", "identity-or-policy-change"),
            ("visibility", "private", "identity-or-policy-change"),
            ("ref", "refs/heads/dev", "unknown")]:
            def altered(path):
                data = self.fetch(path)
                if field in data:
                    data[field] = value
                return data
            r = watch.audit(self.lock, ["RSI-Harness"], altered)
            self.assertEqual(r["unresolved"], ["RSI-Harness"])
            self.assertEqual(r["repositories"]["RSI-Harness"]["status"], status)
            self.assertIsNone(r["review"])
        def redirect(_):
            raise OSError("HTTP 301")
        self.assertEqual(watch.audit(self.lock, ["RSI-Infra"], redirect)["unresolved"], ["RSI-Infra"])
