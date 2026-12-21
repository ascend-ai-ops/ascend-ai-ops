import copy
import json
from pathlib import Path
import unittest

from engine_pair import PINS, validate


class EnginePairTest(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parent
        if root.name == "tests":
            root = root.parent
        self.record = json.loads((root / "examples/engine-pair.json").read_text(encoding="utf-8"))
        self.repos = {key: {"commit": sha} for key, sha in PINS.items()}

    def test_source_pair_blocks_transfer(self):
        record = validate(self.record, self.repos)
        self.assertEqual(record["dispatch_evidence"], "blocked_rebuild_fixture")
        self.assertCountEqual(record["dispatch_sources"].values(), ["missing", "identical"] + ["changed"] * 3)
        self.assertEqual(len(record["add_rms_norm_bias_keys"]), 14)
        self.assertNotIn(24, record["add_rms_norm_bias_keys"])

    def test_both_repositories_pinned(self):
        for key in self.repos:
            wrong = {**self.repos, key: {"commit": "0" * 40}}
            forged = copy.deepcopy(self.record)
            forged["commits"][key] = "0" * 40
            for record, lock in [(self.record, wrong), (forged, wrong), (forged, self.repos), (self.record, {})]:
                with self.assertRaises(ValueError):
                    validate(record, lock)

    def test_reject_evidence_upgrade(self):
        for change in ({"scope": "hardware"}, {"dispatch_evidence": "approved"}, {"speedup": 1.5},
                       {"dispatch_upstream": "0" * 40}, {"add_rms_norm_bias_keys": [24]}):
            with self.assertRaises(ValueError):
                validate({**self.record, **change}, self.repos)

    def test_every_source_and_build_binding_matters(self):
        for group in ("dispatch_sources", "default_910b_build"):
            for key in self.record[group]:
                altered = copy.deepcopy(self.record)
                altered[group][key] = "other"
                with self.assertRaises(ValueError):
                    validate(altered, self.repos)
