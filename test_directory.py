import unittest

import control
import directory


class LandingPage(unittest.TestCase):
    def test_all_repositories_visible(self):
        page = (control.ROOT / "README.md").read_text(encoding="utf-8")
        self.assertEqual(directory.refresh(page), page, "regenerate with python3 -B directory.py")
        self.assertLess(page.index(directory.START), page.index("!["))
        self.assertIn("团队权限", directory.render())

    def test_landing_navigation(self):
        import re
        page = (control.ROOT / "README.md").read_text(encoding="utf-8")
        self.assertEqual(page.count("<details>"), page.count("</details>"))
        for name in ["README.md", "VALIDATION.md"]:
            text = (control.ROOT / name).read_text(encoding="utf-8")
            for link in re.findall(r"\]\(([^)]+)\)", text):
                if not link.startswith(("https://", "#")):
                    self.assertTrue((control.ROOT / link).exists(), link)
