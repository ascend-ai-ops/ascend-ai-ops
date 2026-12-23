from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from recovery_fence import act, fingerprint, govern, history, initialize


class Replacement(unittest.TestCase):
    def setUp(self):
        home = TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.db = Path(home.name)/"fence.db"
        self.anchor = "run scoped"
        self.proof = [{"step":1}]
        initialize(self.db,self.anchor,fingerprint(self.proof))
        self.ticket = govern(self.db,0,"first")

    def answer(self,ticket):
        return dict(challenge=ticket["challenge"],anchor=self.anchor,proofs=self.proof)

    def test_old_mount_and_late_result(self):
        a,t = self.db,self.ticket
        self.assertEqual(act(a,t,"before","first"),"claimed")
        govern(a,1)
        self.assertEqual(act(a,t,"before","first",self.answer(t)),"revoked")
        with self.assertRaises(ValueError):
            govern(a,1,"stale")
        new = govern(a,2,"second")
        self.assertEqual(act(a,t,"before","first"),"obsolete")
        self.assertEqual(act(a,new,"before","first"),"wrong-volume")
        self.assertEqual(act(a,new,"new","second"),"claimed")
        self.assertEqual(act(a,new,"new","first",self.answer(new)),"wrong-volume")
        self.assertEqual(act(a,new,"new","second",self.answer(t)),"wrong-result")
        self.assertEqual(act(a,new,"new","second",self.answer(new)),"verified")
        with self.assertRaises(ValueError):
            govern(a,3)

    def test_exclusive_and_bound(self):
        a,t = self.db,self.ticket
        with ThreadPoolExecutor(4) as pool:
            claims = list(pool.map(lambda w:act(a,t,w,"first"),"abcd"))
        self.assertEqual(sorted(claims),["claimed"]+["occupied"]*3)
        worker = "abcd"[claims.index("claimed")]
        self.assertEqual(act(a,t,"other","first",self.answer(t)),"wrong-worker")
        for key,v in [("challenge","old"),("anchor","other"),("proofs",[{"step":True}])]:
            bad = self.answer(t)
            bad[key] = v
            self.assertEqual(act(a,t,worker,"first",bad),"wrong-result")
        self.assertEqual(act(a,t,worker,"first",self.answer(t)),"verified")
        self.assertEqual(act(a,t,worker,"first",self.answer(t)),"closed")
        self.assertEqual(sum(r.get("status")=="verified" for r in history(a)),1)

    def test_expired_or_edited_permit(self):
        a,t = self.db,self.ticket
        for field,value in [("volume","second"),("anchor","new"),("version",True),
                            ("expires",t["expires"]+1)]:
            self.assertEqual(act(a,dict(t,**{field:value}),"w","first"),"obsolete")
        with patch("recovery_fence.monotonic_ns",return_value=t["expires"]):
            self.assertEqual(act(a,t,"w","first"),"expired")
        self.assertEqual(act(a,t,"w","first"),"claimed")
        with patch("recovery_fence.monotonic_ns",return_value=t["expires"]):
            self.assertEqual(act(a,t,"w","first",self.answer(t)),"expired")
