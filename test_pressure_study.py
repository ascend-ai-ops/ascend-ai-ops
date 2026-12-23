from copy import deepcopy
import unittest

from pressure_archive import DEV,TEST,capture,study
from pressure_methods import score,propose,evaluate
from pressure_review import verify_manifests,accounting,verify_pressure
from delivery_pressure import pressure_schedule


class Study(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _,cls.source,_,_,cls.dev = capture(DEV,"pressure")

    def test_action_credit_and_target(self):
        choices = propose(self.dev)
        self.assertEqual({k:v["selected"] for k,v in choices.items()},
                         {"delivery/raw":"dedicated","delivery/exposure":"adaptive",
                          "delivery_with_diversions/raw":"adaptive",
                          "delivery_with_diversions/exposure":"adaptive"})
        self.assertEqual({v["windows"] for v in choices.values()},{144})
        bad = deepcopy(self.dev)
        leg = bad["reviews"]["transport"]["results"]["adaptive"]
        leg["timely"] -= 10
        self.assertEqual(score(bad,"adaptive","delivery","exposure"),88)
        leg["windows"] = 11
        with self.assertRaisesRegex(ValueError,"trial budget"):
            propose(bad)

    def test_wrong_site_and_missing_sync(self):
        rows = zip(pressure_schedule(self.source["seed"]),self.source["records"])
        case,row = next((c,deepcopy(r)) for c,r in rows if c["site"]=="flush")
        with self.assertRaisesRegex(ValueError,"wrong intervention"):
            verify_pressure(dict(case,site="transport"),row)
        event = row["events"][case["at"]]
        event["flush"][2] = event["flush"][1]
        with self.assertRaisesRegex(ValueError,"file barrier"):
            verify_pressure(case,row)

    def test_group_veto_survives_better_average(self):
        bad = deepcopy(self.dev)
        bad["groups"]["quiet/prompt/retain/adaptive"]["ordinary_missed"] += 100
        outcome = evaluate(propose(self.dev),bad)["delivery/exposure"]
        self.assertGreater(outcome["gain"],0)
        self.assertIn("quiet/prompt/retain/adaptive/ordinary_missed",outcome["reasons"])
        self.assertFalse(outcome["method_review"])

    def test_changed_confirmation_or_missing_shard(self):
        _,source,_,_,_ = capture(TEST,"confirmed")
        row = source["records"][0]
        row["events"][0]["accounted"] = 0
        with self.assertRaisesRegex(ValueError,"confirmation clock"):
            accounting(row)
        with self.assertRaisesRegex(ValueError,"partition manifest"):
            verify_manifests("wrong",list(pressure_schedule(source["seed"])),source["accepted"],[],source["manifests"])

    def test_both_training_and_holdout_vetoes(self):
        result = study()
        self.assertFalse(result["release"])
        for record in result["evaluations"].values():
            self.assertTrue(record["reasons"])
            self.assertFalse(record.get("method_review"))
        for record in result["targets"].values():
            self.assertTrue(record["reasons"])
        self.assertEqual(result["holdout"]["recovered"],2839)
        self.assertEqual(result["holdout"]["totals"]["posting_crossed"],0)
        self.assertEqual(result["interruptions"]["blocked_partial"],3)

    def test_missing_acknowledgment(self):
        from handoff_metrics import metrics
        _,a,_,b,review = capture(TEST,"confirmed")
        counts = metrics(a,b,review)
        self.assertEqual(sum(row["billed"] for row in counts.values()),9216)
        self.assertEqual(sum(row["posted_timely"] for row in counts.values()),5928)
        a["records"][0]["events"][0]["accounted"] = 0
        with self.assertRaisesRegex(ValueError,"confirmation mismatch"):
            metrics(a,b,review)

    def test_residuals_before_and_after_the_injection(self):
        from pressure_questions import losses
        _,source,_,_,_ = capture(TEST,"confirmed")
        questions = list(losses(source))
        self.assertEqual([(q["window"],q["index"],q["first_late"],q["before_intervention"])
                          for q in questions],[(3,5,"finished",True),(120,22,"started",False)])
        self.assertFalse(any(q["release"] for q in questions))
