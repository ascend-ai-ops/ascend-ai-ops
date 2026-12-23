import unittest
from copy import deepcopy

from factor_archive import development
from factor_protocol import seal
from factor_review import audit
from factor_holdout import compare,freeze


class ArchiveControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixed,cls.a,cls.b,cls.report = development()

    def test_regenerate_results(self):
        self.assertEqual(self.report["windows"],160)
        self.assertIs(self.report["release"],False)
        for experiment in self.report["arms"].values():
            for shapes in experiment["groups"].values():
                for cells in shapes.values():
                    self.assertEqual(len({x["offered"] for x in cells.values()}),1)
                    self.assertEqual(cells["merge"]["overtakes"],0)
                    self.assertEqual(cells["priority"]["merged"],0)

    def test_reject_renamed_modes_and_dropped_batches(self):
        for msg in ("treatment","unmatched block","dropped requests"):
            raw = deepcopy(self.a)
            trial = raw["rows"][0]["trials"][0]
            if msg=="treatment":
                trial["prioritize"] = not trial["prioritize"]
            if msg=="unmatched block":
                raw["rows"][0]["trials"].reverse()
            if msg=="dropped requests":
                trial["calls"].pop()
            with self.assertRaisesRegex(ValueError,msg):
                audit(raw,self.fixed,"a")

    def test_recycled_and_changed_plans_are_rejected(self):
        trial = seal("rev","another")
        plan = freeze(trial)
        self.assertEqual(len({m["explored"] for g in plan["selections"].values() for m in g.values()}),1)
        with self.assertRaisesRegex(ValueError,"reused draw"):
            compare(self.a,self.b,dict(trial,plan=plan),"rev","another")
        with self.assertRaisesRegex(ValueError,"proposal drift"):
            compare(self.a,self.b,dict(trial,plan=dict(plan,release=True)),"rev","another")


class BlindControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from factor_archive import replay
        cls.evidence = replay()

    def test_experiment_count(self):
        self.assertEqual(self.evidence["development"]["windows"],160)
        self.assertEqual(self.evidence["holdout"]["windows"],160)
        self.assertEqual(self.evidence["shadow"]["replays"],12)
        self.assertFalse(self.evidence["holdout"]["independent"]["release"])
        for g,choices in self.evidence["proposals"].items():
            self.assertEqual(len(choices),3)
            self.assertTrue(all(t["explored"]==100 for t in choices.values()))

    def test_different_profiles_do_not_share_exposure(self):
        experiments = self.evidence["development"]["arms"]["reserve"]
        for site in ("a","b"):
            groups = experiments["groups"][site]
            self.assertEqual(groups["paced"]["merge"]["merged"],0)
            self.assertGreater(groups["burst"]["merge"]["merged"],0)
        plans = self.evidence["proposals"]["occupancy"]
        self.assertEqual(plans["worst_regret"]["rule"][0],["reserve","merge"])
        self.assertEqual(plans["observed"]["rule"][0],["reserve","raw"])

    def test_each_decision_has_own_baseline(self):
        review = self.evidence["holdout"]["independent"]
        for name,record in review["objectives"].items():
            self.assertEqual(record["restore"],"delivery")
            self.assertEqual(record["change"]["rollback"],
                             self.evidence["proposals"]["delivery"][name]["rule"])
        for goal,methods in review["methods"].items():
            for name,record in methods.items():
                expected = self.evidence["proposals"][goal][record["restore"]]["rule"]
                self.assertEqual(record["change"]["rollback"],expected)
                if record["change"]["status"]=="same":
                    self.assertEqual(self.evidence["proposals"][goal][name]["rule"],expected)

    def test_measured_counterexample_and_layer_veto(self):
        report = self.evidence["holdout"]
        groups = report["arms"]["reserve"]["groups"]
        a,b = [groups[k]["paced"] for k in ("a","b")]
        self.assertEqual([r["merge"]["merged"] for r in [a,b]],[42,88])
        self.assertEqual(b["raw"]["ordinary"]-b["merge"]["ordinary"],111)
        checks = report["independent"]
        self.assertEqual(checks["methods"]["occupancy"]["observed"]["change"]["status"],"reject")
        self.assertEqual(checks["executions"]["occupancy"]["observed"]["status"],"review")
        self.assertEqual(checks["objectives"]["worst_regret"]["change"]["status"],"review")
        self.assertFalse(self.evidence["release"])
