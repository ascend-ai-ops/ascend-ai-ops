from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from site_guard import audit, setup, transition
from site_replay import load_site
from site_review import ARCHIVE
from site_window import TTL, binding, compatible, decide
from observability.paths import TARGET
from path_review import expected


class GuardTest(unittest.TestCase):
    def setUp(self):
        home = TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.path = Path(home.name)/"grants"
        self.obj = Path(home.name)/"object"
        self.obj.write_bytes(b"authorized")
        setup(self.path)
        self.call = partial(transition,self.path,1,key="test-read",clock=lambda:10,receipt=self.obj)
        self.call("reserve",expected=sha256(b"authorized").hexdigest(),expires=100)

    def test_two_clients(self):
        self.assertEqual(self.call("get"),(403,b""))
        self.call("arm",expires=50)
        with ThreadPoolExecutor(2) as pool:
            replies = list(pool.map(self.call,["get","get"]))
        self.assertEqual(sorted(replies),[(200,b"authorized"),(409,b"")])
        self.assertEqual([x[1] for x in audit(self.path)["trace"]],
                         ["reserve","inactive","arm","served","duplicate"])

    def test_revoke(self):
        self.call("arm",expires=50)
        self.assertEqual(self.call("get",key="someone-else"),(403,b""))
        self.call("cancel")
        self.assertEqual(self.call("get"),(403,b""))
        self.assertEqual(self.call("arm",expires=50),(403,b""))

    def test_expires_while_loading(self):
        with self.assertRaises(ValueError):
            self.call("arm",expires=101)
        self.call("arm",expires=50)
        self.assertEqual(self.call("get",clock=iter([49,50]).__next__),(403,b""))
        self.assertEqual(audit(self.path)["grants"][0][-1],"expired")

    def test_changed_object(self):
        self.call("arm",expires=50)
        self.obj.write_bytes(b"different")
        self.assertEqual(self.call("get"),(412,b""))
        self.assertEqual(self.call("get"),(403,b""))


class SamplingTest(unittest.TestCase):
    def setUp(self):
        self.frame = load_site()[0]["inventory"]
        ref = expected(0)
        ref["site_binding",None,None] = binding(0,self.frame)
        rows = []
        for (metric,key,unit),value in ref.items():
            tags = dict(TARGET,__name__=metric)
            if key:
                tags.update(resource=key,unit=unit)
            rows.append(dict(metric=tags,value=[3,str(value)]))
        self.obs = dict(issued=1,scraped=2,at=3,rows=rows)
        self.plan = partial(decide,0,self.frame,self.obs,ARCHIVE,True)

    def test_fresh_only(self):
        self.assertEqual(self.plan(1)["route"],"east")
        self.assertIsNone(self.plan(TTL)["route"])
        self.obs["scraped"] = 1
        self.assertIsNone(self.plan(1)["route"])
        self.obs["scraped"] = 2
        self.frame["age_ms"] += 1
        self.assertIsNone(self.plan(1)["route"])

    def test_no_silent_retarget(self):
        decision = self.plan(1)
        first = dict(decision=decision,inventory=self.frame,seq=1,start=1,end=2,allowed=True,monitor=self.obs)
        last = dict(first,seq=2,start=3,end=4,monitor=dict(issued=4,scraped=5,at=6))
        self.assertTrue(compatible(first,last))
        self.assertFalse(compatible(first,dict(last,seq=3)))
        self.assertFalse(compatible(first,dict(last,decision=dict(decision,route="west"))))
        self.assertFalse(compatible(first,dict(last,end=1+2*TTL)))

    def test_mixed_frames_and_replayed_tags(self):
        from copy import deepcopy
        for change in ("time","frame","duplicated","foreign","malformed","no_tag"):
            obs = deepcopy(self.obs)
            rows = obs["rows"]
            if change=="time":
                rows[0]["value"][0] = 2.9
            if change=="frame":
                rows[1]["value"][1] = "4"
            if change=="duplicated":
                rows.append(rows[-1])
            if change=="foreign":
                rows[-1]["metric"]["instance"] = "other"
            if change=="malformed":
                rows[1]["value"][1] = "inf"
            if change=="no_tag":
                rows.pop()
            self.assertEqual(decide(0,self.frame,obs,ARCHIVE,True,1)["reason"],"telemetry")

    def test_missing_approval(self):
        self.assertEqual(decide(0,self.frame,self.obs,ARCHIVE,1,1)["reason"],"manual")


class WindowArchive(unittest.TestCase):
    def test_monitor_time_reversal_cancels_reservation(self):
        import json
        raw = Path(__file__).with_name("examples").joinpath("window-51307206293.json").read_bytes()
        window = json.loads(raw)["frames"][0]
        first,last = window["first"],window["last"]
        self.assertTrue(compatible(first,last))
        # Each frame still passes its own scrape and binding checks.
        monitor = last["monitor"]
        for field in ("issued","scraped","at"):
            monitor[field] -= 10
        for row in monitor["rows"]:
            row["value"][0] -= 10
        self.assertEqual(decide(last["seq"],last["inventory"],monitor,ARCHIVE,last["allowed"],
                                last["end"]-last["start"]),last["decision"])
        self.assertFalse(compatible(first,last))

    def test_cross_domain_transfer(self):
        from window_questions import run
        result = run()
        self.assertEqual(result["first_cases"],["cut","loss","pressure","late_revoke"])
        self.assertEqual(result["refreshed_cases"],["late_revoke"])
        self.assertEqual(result["first"],dict(false_accept=4,false_reject=0))
        self.assertEqual(result["refreshed"],dict(false_accept=1,false_reject=0))
        self.assertEqual(result["ambiguous"],5)
        self.assertTrue(result["unresolved"])
        self.assertFalse(result["release"])

    def test_traces_and_mutations(self):
        from copy import deepcopy
        import json
        from window_review import audit
        from window_questions import ROOT
        data = json.loads((ROOT/"window-51307206293.json").read_bytes())
        check = partial(audit,commit="60b0f15fe103bdefc52007a6dddf08696be2c099",run="51307206293")
        self.assertEqual(check(data),dict(samples=22,read_receipts=5,denied=3,duplicates=1,
                     cancelled=4,filesystem_groups=1,release=False))
        for keys,value in [
                (("frames",0,"first","monitor","scraped"),0),
                (("frames",2,"last","inventory","services","east","mount","available"),10**12),
                (("frames",1,"last","decision","route"),"east"),
                (("frames",0,"replies",1,"bytes"),1),
                (("frames",3,"last","monitor","rows",0,"value",1),"1"),
                (("frames",4,"armed"),True),
                (("frames",7,"last","decision","streams"),3),
                (("frames",8,"replies",0,"status"),200),
                (("frames",9,"first","allowed"),True),
                (("servers","east","grants",0,2),10**18),
                (("servers","east","trace",1,2),1),
                (("servers","west","trace",0,1),"arm"),
                (("servers","west","grants",1,3),"used")]:
            with self.subTest(keys=keys):
                altered = deepcopy(data)
                dst = altered
                for k in keys[:-1]:
                    dst = dst[k]
                dst[keys[-1]] = value
                with self.assertRaises(ValueError):
                    check(altered)
