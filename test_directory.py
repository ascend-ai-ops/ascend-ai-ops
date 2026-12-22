import unittest

import control
import directory


class LandingPage(unittest.TestCase):
    def test_all_repositories_visible(self):
        page = (control.ROOT / "README.md").read_text(encoding="utf-8")
        self.assertEqual(directory.refresh(page), page, "regenerate with python3 -B directory.py")
        for asset in ("overview.png", "01-Global-Ops.jpg", "02-CTYun-Day.jpg"):
            self.assertLess(page.index(asset), page.index(directory.START))
        for chapter in ("#architecture", "#operator"):
            self.assertIn("https://ascend-ai-ops.github.io/ascend-ai-ops/" + chapter, page)
        self.assertNotIn("团队权限", directory.render())
        for name in ("ascend-serving", "ray-ascend", "inference-rsi", "RSI-Harness", "RSI-Infra",
                     "vllm-ascend", "vllm-ascend-dispatch-ab"):
            self.assertIn(f"](https://github.com/ascend-ai-ops/{name})", directory.render())

    def test_landing_navigation(self):
        import re
        page = (control.ROOT / "README.md").read_text(encoding="utf-8")
        self.assertEqual(page.count("<details>"), page.count("</details>"))
        for name in ["README.md", "VALIDATION.md"]:
            text = (control.ROOT / name).read_text(encoding="utf-8")
            for link in re.findall(r"\]\(([^)]+)\)", text):
                if not link.startswith(("https://", "#")):
                    self.assertTrue((control.ROOT / link).exists(), link)
