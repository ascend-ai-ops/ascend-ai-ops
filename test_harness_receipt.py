import json
from pathlib import Path
import unittest

from harness_receipt import SOURCE_COMMIT, extract, validate


class HarnessReceiptTest(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parent
        if root.name == "tests":
            root = root.parent
        self.example = json.loads((root / "examples/harness.json").read_text(encoding="utf-8"))

    def test_pinned_smoke(self):
        receipt = validate(self.example, SOURCE_COMMIT)
        self.assertTrue(receipt["underpowered"])
        self.assertEqual(receipt["counts"]["holdout_trials"], 44)

    def test_commit_must_be_pinned_even_if_both_changed(self):
        wrong = "0" * 40
        for reported, pinned in [(wrong, SOURCE_COMMIT), (SOURCE_COMMIT, wrong), (wrong, wrong)]:
            with self.assertRaises(ValueError):
                validate(dict(self.example, source_commit=reported), pinned)

    def test_reject_claims_raw_fields_and_incomplete_receipts(self):
        for change in ({"scope": "model_uplift"}, {"underpowered": False}, {"underpowered": 1},
                       {"holdout_used": False}, {"schema": "v2"}, {"prompt": "extra"}, {"counts": None}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate({**self.example, **change}, SOURCE_COMMIT)
        for key in self.example:
            with self.assertRaises(ValueError):
                validate({k: v for k, v in self.example.items() if k != key}, SOURCE_COMMIT)

    def test_counts_require_exact_integer_values(self):
        counts = self.example["counts"]
        for key, value in counts.items():
            for replacement in (value + 1, float(value), bool(value), str(value)):
                with self.subTest(key=key, value=replacement), self.assertRaises(ValueError):
                    validate(dict(self.example, counts={**counts, key: replacement}), SOURCE_COMMIT)
        with self.assertRaises(ValueError):
            validate(dict(self.example, counts=dict(counts, extra=1)), SOURCE_COMMIT)

    def test_receipt_cannot_substitute_for_raw_inputs(self):
        with self.assertRaises(ValueError):
            extract(self.example, self.example, SOURCE_COMMIT)
