import unittest
from copy import deepcopy

from handoff_archive import THIRD,lanes
from handoff_review import compare,source_review


class DeliveryLanes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixed,cls.source,_,cls.successor,cls.report = lanes()

    def test_control_and_delayed_dispositions(self):
        r = self.report
        self.assertEqual((r["billable"],r["retries"],r["original_misses"]),(6144,1864,2187))
        self.assertFalse(r["release"])
        self.assertEqual(r["reviews"]["split"]["status"],"reject")
        self.assertEqual(r["reviews"]["split_delay"]["status"],"review")
        for m,miss in zip(("pool","split","pool_delay","split_delay"),(0,0,9,0)):
            stats = r["modes"][m]
            self.assertEqual(stats["priority_missed"],miss)
            self.assertEqual(stats["seen16"],24)
            self.assertEqual(stats.get("injected",0),24 if m.endswith("_delay") else 0)

    def test_invalid_writer_proof(self):
        a = deepcopy(self.source)
        events = next(row["events"] for row in a["records"] if row.get("second"))
        item = events[16]
        item["writer_id"] = events[15]["writer_id"]
        with self.assertRaisesRegex(ValueError,"writer timeline"):
            source_review(self.fixed,a,THIRD[1],THIRD[0],paired="lanes")

    def test_missing_delay(self):
        a = deepcopy(self.source)
        item = next(e for row in a["records"] for e in [row["events"][15]]
                    if e["writing"]-e["started"]>=85_000_000)
        item["writing"] = item["started"]
        with self.assertRaisesRegex(ValueError,"ordinary delay missing"):
            source_review(self.fixed,a,THIRD[1],THIRD[0],paired="lanes")

    def test_replayed_and_foreign_receipts(self):
        target = deepcopy(self.successor)
        target["repeats"][0][0] = "accept"
        with self.assertRaisesRegex(ValueError,"recovery accounting"):
            compare(self.source,target,self.fixed,THIRD[1],THIRD[0],paired="lanes")
        with self.assertRaisesRegex(ValueError,"changed experiment"):
            source_review(self.fixed,self.source,THIRD[1],"other",paired="lanes")
