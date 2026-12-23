from copy import deepcopy
import json
from pathlib import Path
from unittest import TestCase

from recipient_evidence import COPY, study
from recipient_review import audit
from recipient_watch import verify


class ReceiverCopies(TestCase):
    @classmethod
    def setUpClass(cls):
        source = Path(__file__).with_name("examples") / ("recipient-watch-" + COPY[0] + ".json")
        cls.data = json.loads(source.read_bytes())

    def test_three_experiments(self):
        result = study()
        self.assertEqual(result["restoration"], dict(
            false_absences=["1/0", "1/1", "1/3", "1/5"], held=6, verified_absent=2,
            final_units=5, disputed=["1/1"], release=False))
        self.assertEqual(result["alerts"]["restored"], [["WorkOrderDispute", "desk"]])
        self.assertFalse(result["release"])

    def test_reject_inconsistent_trace(self):
        for key, path, value in [
            ("owners", [0, 1], "0" * 64),
            ("old_copy", ["result", "blocked"], False),
            ("fresh_copy", ["manifest", "rows", 0, 2], None),
            ("late", ["state", "units", 0, 3], 99),
            ("conflict", ["state", "phases", 1, 2], "posted"),
        ]:
            with self.subTest(key=key):
                record = deepcopy(self.data["recipient-flow"])
                target = record[key]
                for part in path[:-1]:
                    target = target[part]
                target[path[-1]] = value
                with self.assertRaises(ValueError):
                    audit(record, COPY[1], COPY[0])

    def test_scrape_recovery_requires_live_endpoint(self):
        frames = deepcopy(self.data["handoff-trace"])
        frames[-1]["up"] = [0]
        with self.assertRaises(ValueError):
            verify(frames)
