import json
from pathlib import Path
import unittest

from handoff_archive import paired
from handoff_metrics import FIELDS,metrics
from handoff_panel_review import archived,verify


class Monitor(unittest.TestCase):
    def test_queries_and_reconciliation(self):
        _,a,_,b,report = paired()
        data = metrics(a,b,report)
        board = json.loads((Path(__file__).parent/"observability/handoff.json").read_bytes())
        self.assertEqual(len(board["panels"]),len(FIELDS))
        for i,panel in enumerate(board["panels"],1):
            self.assertEqual(panel["id"],i)
            self.assertIn('kind="'+FIELDS[i-1]+'"',panel["targets"][0]["expr"])
        self.assertEqual(data["standby"]["standby"],20)
        self.assertEqual(sum(v["billed"] for v in data.values()),6144)
        self.assertEqual(sum(v["timely"] for v in data.values()),3512)
        b["accepted"].pop()
        with self.assertRaisesRegex(ValueError,"disagree"):
            metrics(a,b,report)

    def test_outage_is_not_zero(self):
        with self.assertRaisesRegex(ValueError,"stage count"):
            verify([], {})

    def test_pinned_monitor_and_false_recovery(self):
        data,counts = archived()
        self.assertEqual(counts,[36,35,36,0,36])
        trace = data["trace"]
        trace[3]["panels"]["1"]["writer"] = 0
        with self.assertRaisesRegex(ValueError,"panel totals"):
            verify(trace,data["metrics"])
        trace[3]["panels"]["1"].clear()
        trace[4]["alerts"] = trace[3]["alerts"]
        with self.assertRaisesRegex(ValueError,"observation or alert"):
            verify(trace,data["metrics"])
