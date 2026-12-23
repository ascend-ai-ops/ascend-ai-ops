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
        first = dict(decision=decision,inventory=self.frame,seq=1,start=1,end=2)
        last = dict(first,seq=2,start=3,end=4)
        self.assertTrue(compatible(first,last))
        self.assertFalse(compatible(first,dict(last,seq=3)))
        self.assertFalse(compatible(first,dict(last,decision=dict(decision,route="west"))))
        self.assertFalse(compatible(first,dict(last,end=1+2*TTL)))
