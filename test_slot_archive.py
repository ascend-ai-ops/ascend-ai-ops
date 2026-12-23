import unittest

from slot_archive import paired
from slot_diagnostics import diagnose
from slot_pair import check_pairs
from slot_protocol import design
from slot_review import one


class PairedReview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seal, cls.a, cls.b, cls.summary = paired()

    def test_priority_counts(self):
        for mode,key in (("fifo","rows"),("priority","priority_rows")):
            result = self.summary[mode]
            self.assertFalse(result["review"]["release"])
            self.assertEqual(result["totals"]["windows"],64)
            for raw in (self.a,self.b):
                metrics = diagnose(raw,key)
                for arm,counts in metrics["by_arm"].items():
                    stats = self.summary["sites"][raw["sample"]][arm]
                    self.assertEqual(counts["late"],stats["control" if key=="rows" else "priority"]["priority"])
            for goal in result["review"]["execution"].values():
                self.assertEqual(goal["method"]["decision"],"same")
            for check in result["review"]["objectives"].values():
                self.assertEqual(check["change"]["decision"],"same")

    def test_reject_dropped_and_early_requests(self):
        case = design(self.a["seed"],"a")[0]
        row = self.a["priority_rows"][0]["trials"][0]
        base = self.a["workers"][0][2]["digest"]
        with self.assertRaisesRegex(ValueError,"dropped"):
            one(case,dict(row,calls=row["calls"][:-1]),base)
        with self.assertRaisesRegex(ValueError,"command receipt"):
            one(case,dict(row,admissions=[row["begin"]-1]+row["admissions"][1:]),base)

    def test_cannot_relabel_fifo_as_priority(self):
        with self.assertRaisesRegex(ValueError,"queue mode"):
            check_pairs(dict(self.a,priority_rows=self.a["rows"]))
