from copy import deepcopy
from unittest import TestCase

from capacity_archive import replay
from capacity_plan import design
from capacity_review import inference,orders,sha
from capacity_search import DEVELOPMENT


class CapacityEvidence(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.site = replay(*DEVELOPMENT)["a"]

    def test_no_double_use_or_early_replica(self):
        case = next(design(self.site["seed"],"a"))
        row = next(t for t in self.site["cases"][0]["series"] if t["arm"]=="reserve")
        actors = [w[0] for w in self.site["workers"]]
        for field in ("route","score","early","removed"):
            sample = deepcopy(row)
            if field=="removed":
                sample["calls"].pop()
            elif field=="score":
                sample["calls"][0][4] -= 1
            elif field=="early":
                sample["admissions"][0] = sample["start"]-1
            else:
                i = next(i for i,t in enumerate(sample["admissions"]) if i%2 and
                         sample["marks"]["decide"]<t<sample["marks"]["cut"])
                sample["calls"][i][1] = actors[1]
            with self.subTest(field=field),self.assertRaises(ValueError):
                inference(sample,case,actors)

    def test_bad_handoff_or_billing(self):
        for i,keys,value in (
                (0,("service","rows",1,3),sha("substitute")),
                (0,("steps",2,2),1),
                (0,("meter",-1,"line","units"),-1),
                (0,("marks","cut"),1),
                (0,("service","before",2),"manual"),
                (3,("service","after",2),"auto"),
                (3,("service","grant"),1)):
            case = list(design(self.site["seed"],"a"))[i]
            sample = deepcopy(self.site["cases"][i]["series"][0])
            item = sample
            for k in keys[:-1]:
                item = item[k]
            item[keys[-1]] = value
            with self.subTest(keys=keys),self.assertRaises(ValueError):
                orders(sample,case,self.site["host"],self.site["prior"],self.site["workers"][1][0],200000000)


class Withdrawals(TestCase):
    def test_isolated_verdict_and_retry(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from capacity_revert import setup,route,switch,decisions
        rules = decisions()
        with TemporaryDirectory() as root:
            path = Path(root)/"stage.db"
            setup(path,"trial", "methods/cost",rules)
            for key,proof,gate in (("other",rules,"methods/cost"),
                                   ("trial",dict(rules,verdict="stale"),"methods/cost"),
                                   ("trial",rules,"methods/service")):
                with self.assertRaises(PermissionError):
                    switch(path,key,proof,gate,0)
            switch(path,"trial",rules,"methods/cost",0)
            with self.assertRaises(PermissionError):
                route(path,"trial",rules)
            with self.assertRaises(PermissionError):
                switch(path,"trial",rules,"methods/cost",0)
            switch(path,"trial",rules,"local/cost-early",1)
            arm,history = route(path,"trial",rules)
            self.assertEqual(arm,"demand")
            self.assertEqual(len(history),2)

    def test_reviewed_return_receipts(self):
        from capacity_evidence import RESTORED,restored
        from capacity_revert import verify
        from pathlib import Path
        import json
        run,commit,_ = RESTORED
        self.assertEqual(restored()["withdrawals"],12)
        data = json.loads(Path(__file__).with_name("examples").joinpath("return-"+run+".json").read_bytes())
        for keys,value in (
            (("withdrawals",0,"selected"),"reserve"),
            (("withdrawals",0,"history",0,3),"screen"),
            (("withdrawals",0,"duplicate_denied"),0),
            (("cases",0,"series",0,"mode"),"reserve")):
            trial = deepcopy(data)
            target = trial
            for k in keys[:-1]:
                target = target[k]
            target[keys[-1]] = value
            with self.subTest(keys=keys),self.assertRaises(ValueError):
                verify(trial,commit,run+"-1")


class ReuseEvidence(TestCase):
    def test_no_carry_over_after_manual_control(self):
        from capacity_cache import verify_cache
        from capacity_evidence import REUSED
        raw = replay(*REUSED)["a"]
        found = [next(r for r in case["series"] if r["arm"]=="cached") for case in raw["cases"]]
        self.assertEqual(verify_cache(raw)["clears"],2)
        for invalid in (0,4):
            result = found[invalid]["service"]
            self.assertFalse(result["cache"][2])
            result["cache"][2] = True
            with self.assertRaises(ValueError):
                verify_cache(raw)
            result["cache"][2] = False
        raw["host"]["boot"] = "0"*64
        with self.assertRaises(ValueError):
            verify_cache(raw)

    def test_reversed_trials_have_matched_invoices_and_cohorts(self):
        from capacity_evidence import ROTATED,summarize
        from capacity_cache import verify_cache
        data = replay(*ROTATED)
        summary = summarize(data,3)
        self.assertEqual(summary["cached"]["billed"],168)
        self.assertEqual(summary["demand"]["updates"],72)
        self.assertEqual(sum(x["cached"]["windows"] for x in data["review"]["cohorts"].values()),48)
        for pair in data["review"]["cohorts"].values():
            for field in ("priority","batches","recoveries","windows"):
                self.assertEqual(pair["demand"][field],pair["cached"][field])
        raw = data["a"]
        first = next(r for r in raw["cases"][0]["series"] if r["mode"]=="cached")
        first["service"]["cache"][2] = True
        with self.assertRaises(ValueError):
            verify_cache(raw)


class ControlWriteEvidence(TestCase):
    def test_control_transaction_must_precede_grant_attempt(self):
        from capacity_evidence import WRITES,controls
        from capacity_review import audit
        from control_wait import WAYS
        data = replay(*WRITES)
        rows = controls(data)["all"]
        self.assertEqual(len({rows[arm]["batches"] for arm in WAYS}),1)
        self.assertEqual(rows["inline"]["concurrent"],0)
        self.assertGreater(rows["offload"]["concurrent"],0)
        self.assertGreater(rows["serve"]["concurrent"],0)
        run,commit,_ = WRITES
        for field in ("drain","interval","released"):
            sample = deepcopy(data["a"])
            row = sample["cases"][2]["series"][0]
            if field=="interval":
                row["marks"]["interval"][1] = row["marks"]["interval"][0]+10
            else:
                row["marks"][field] = row["service"]["begin"]+1
            with self.subTest(field=field),self.assertRaises(ValueError):
                audit(sample,"a",commit,run+"-1",WAYS)
