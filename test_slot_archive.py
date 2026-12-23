import unittest

from slot_archive import paired,combined
from slot_diagnostics import diagnose,ordinary_review
from slot_pair import check_pairs
from slot_protocol import design
from slot_review import one


class PairedReview(unittest.TestCase):
    sample = staticmethod(paired)

    @classmethod
    def setUpClass(cls):
        cls.seal, cls.a, cls.b, cls.summary = cls.sample()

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

    def test_separate_ordinary_traffic(self):
        data = ordinary_review(self.a,self.b,self.summary)
        for sample,site in data.items():
            for name,outcome in site.items():
                self.assertEqual(outcome["ordinary_regressed"],
                         outcome["candidate"]["ordinary_late"]>outcome["control"]["ordinary_late"])
        if self.sample is paired:
            self.assertTrue(all(r["ordinary_regressed"] for r in data["a"].values()))


class CombinedReview(PairedReview):
    sample = staticmethod(combined)

    def test_separate_budget_and_inputs(self):
        from slot_pair import merged
        self.assertEqual(self.seal["merge_limit"],2)
        _,a,b,_ = paired()
        self.assertEqual(len({x["seed"] for x in (a,b,self.a,self.b)}),4)
        seal = dict(self.seal,merge_limit=1)
        with self.assertRaisesRegex(ValueError,"batch limit"):
            merged(self.a,self.b,seal,seal["commit"],seal["run"])

    def test_limit_review_to_observed_decisions(self):
        self.assertEqual(self.summary["decisions"],
                dict(reuse="review",snapshot="reject",reserve="review",**{"yield":"review"}))
        self.assertFalse(self.summary["release"])
        for mode in ("fifo","priority"):
            for check in self.summary[mode]["review"]["execution"].values():
                for policy in check["strategies"].values():
                    self.assertEqual(policy["decision"],"reject")
        groups = ordinary_review(self.a,self.b,self.summary)
        self.assertEqual(sum(r["yield"]["candidate"]["merged_calls"] for r in groups.values()),643)
        self.assertEqual(sum(r["yield"]["candidate"]["ordinary_late"] for r in groups.values()),778)
