import json
from pathlib import Path
from unittest import TestCase

from proof_crash import partition
from proof_monitor import FIELDS
from proof_score import decide


class Monitor(TestCase):
    def test_held_is_distinct(self):
        stage = dict(unconfirmed=["1/3"],accepted=[["1/1",10,"x"]],pending=["1/2","1/3"])
        result = partition(stage)
        self.assertEqual(result["hold"],["1/3"])
        self.assertEqual(result["not_started"],["1/2"])
        self.assertFalse(result["release"])

    def test_panel_contract(self):
        board = json.loads(Path(__file__).with_name("observability").joinpath("service-confirmation.json").read_bytes())
        self.assertEqual(len(board["panels"]),len(FIELDS))
        for i,(p,k) in enumerate(zip(board["panels"],FIELDS),1):
            self.assertEqual(p["id"],i)
            self.assertIn('kind="'+k+'"',p["targets"][0]["expr"])

    def test_method_veto_not_offset_by_reward(self):
        values = {k:dict(counts=dict(service=5,confirmed=4),reward=dict(service=2,confirmed=0))
                  for k in ("serial","pruned","fenced","reserve")}
        values["reserve"]["reward"].update(service=8,confirmed=7)
        report = dict(reviews={"fenced":{"status":"review"},"reserve":{"status":"reject"}})
        outcome = decide(values,report)
        self.assertEqual(outcome["method"]["status"],"reject")
        self.assertEqual(outcome["selection"]["service"],"serial")
        report["reviews"]["reserve"]["status"] = "review"
        alternative = decide(values,report)
        self.assertEqual(alternative["method"]["status"],"review")
        self.assertEqual(alternative["target"],outcome["target"])
        self.assertFalse(alternative["release"])
