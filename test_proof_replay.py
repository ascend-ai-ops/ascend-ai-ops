from copy import deepcopy
import json
from pathlib import Path
from unittest import TestCase

from handoff_interruption import sample
from proof_crash import verify as check_crash
from proof_monitor import verify
from proof_replay import study,OBS


class ArchivedConfirmation(TestCase):
    def test_complete_trial(self):
        summary = study()
        for name in ("development","holdout"):
            trial = summary[name]
            self.assertEqual(trial["windows"],144)
            self.assertEqual(trial["orders"],9216)
            self.assertEqual(trial["updates"],1728)
            self.assertEqual(trial["recovered"],trial["retries"])
            self.assertTrue(all(r["status"]=="reject" and not r["release"]
                                for r in trial["local_review"].values()))
        second = summary["holdout"]
        self.assertEqual([r["window"] for r in second["coverage"]["missing"]],[116,125,144])
        self.assertTrue(all(r["windows"]==30 for r in second["coverage"]["matched"].values()))
        self.assertEqual(summary["governance"]["method"]["difference"],{"service":-70,"confirmed":-94})
        self.assertEqual(summary["governance"]["target"]["status"],"needs_customer_review")
        self.assertFalse(summary["release"])

    def test_reject_replay_of_held_work(self):
        data = json.loads(Path(__file__).with_name("examples").joinpath("proof-watch-"+OBS[0]+".json").read_bytes())
        crash = deepcopy(data["proof-crash"]["records"])
        row = crash[2]["disposition"]
        row["not_started"].append(row["hold"].pop())
        with self.assertRaises(ValueError):
            check_crash(crash,*sample())
        for slot in ("panels","alerts"):
            copy = deepcopy(data["proof-trace"])
            copy[-1][slot].clear()
            with self.assertRaises(ValueError):
                verify(copy,data["proof-metrics"])
