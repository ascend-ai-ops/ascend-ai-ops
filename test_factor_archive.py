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
