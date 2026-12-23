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
