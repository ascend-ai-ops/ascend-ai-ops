from copy import deepcopy
from pathlib import Path
import json
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from manual_archive import evidence, FILES, read, RUN, COMMIT
from manual_review import audit
from manual_trial import run
from site_cost import audit as costs


class ManualArchive(unittest.TestCase):
    def test_real_rejections_and_no_transfer(self):
        case,source = evidence()
        self.assertEqual([r["updates"] for r in case["reasons"]],[1,2,4])
        self.assertTrue(all(r["injected"] and r["changed"]==["rng"] for r in case["reasons"]))
        self.assertEqual((case["status"],case["accepted_batches"],case["source"]["units"],
                          case["additional_units"]),("manual_review",0,3,0))
        clock,*sites = [json.loads(read(f)) for f in FILES[2:]]
        with self.assertRaises(ValueError):
            costs(clock,COMMIT,RUN,sites)
        for number in (8,9,10):
            changed = deepcopy(clock)
            jobs=[j for j in changed["jobs"] if j["name"]=="site3 / candidate"]
            next(s for s in jobs[0]["steps"] if s["number"]==number)["conclusion"]="success"
            with self.assertRaises(ValueError):
                costs(changed,COMMIT,RUN,sites,exhausted=True)

    def test_even_match_only_returns_to_review(self):
        case,source = evidence()
        original = deepcopy(case)
        runtime = dict(image="sha256:"+"f"*64,size=5,packages=dict(torch="2.7.1+cpu",numpy="2.2.6",ray=None))
        matched = dict(eligible=True,cpu=source,elapsed=[[i,i] for i in range(1,6)])
        with TemporaryDirectory() as directory,patch("manual_trial.reader_image",return_value=runtime), \
             patch("manual_trial.execute",return_value=matched) as probe:
            result = run(Path(directory)/"case.db","f"*32,"a"*64,case,source,runtime)
            probe.assert_called_once()
        result.update(commit="abc",run="test")
        outcome = audit(result,"abc","test")
        self.assertTrue(outcome["compatible"])
        self.assertFalse(outcome["release"])
        self.assertTrue(outcome["operator_review_required"])
        self.assertEqual(case,original)
        for path,value in [(("release",),True),(("simulation",),False),(("events",1,"outcome"),"approved"),
                           (("receipt","updates"),1),(("state","remaining"),1),(("probe","eligible"),False),
                           (("events",9,"receipt"),"stale"),(("events",8,"outcome"),"downloaded")]:
            edited = deepcopy(result)
            entry = edited
            for key in path[:-1]:
                entry = entry[key]
            entry[path[-1]]=value
            with self.subTest(field=path),self.assertRaises(ValueError):
                audit(edited,"abc","test")

    def test_isolated_rehearsal(self):
        raw = read(("manual-rehearsal-51330058148.json",
                    "fa3e1e0a33dbb9f16d1f80f1595b806ae93c95a0c92b823c18a396c3e4d28e63"))
        report = json.loads(raw)
        def verify(data):
            return audit(data,"926023acd3f6258230b58eda973f6f52024fcb7b","51330058148")
        self.assertEqual(verify(report),dict(simulation=True,operator_review_required=True,
                                             probes=1,updates=1,compatible=False,release=False))
        mutations = [(("state","owner"),"worker-a"),
                     (("state","phase"),"ready"),
                     (("events",7,"actor"),report["events"][6]["actor"]),
                     (("events",7,"outcome"),"claimed"),
                     (("events",9,"at"),report["end"]),
                     (("receipt","permit"),report["events"][1]["subject"])]
        for path,value in mutations:
            edited = deepcopy(report)
            entry = edited
            for key in path[:-1]:
                entry = entry[key]
            entry[path[-1]] = value
            with self.subTest(field=path),self.assertRaises(ValueError):
                verify(edited)

    def test_action_clock_needs_utc(self):
        from site_cost import utc
        self.assertEqual(utc("2026-12-23T12:09:46Z").utcoffset().total_seconds(),0)
        for stamp in ("2026-12-23T12:09:46","2026-12-23T12:09:46-02:00",None):
            with self.assertRaises(ValueError):
                utc(stamp)
