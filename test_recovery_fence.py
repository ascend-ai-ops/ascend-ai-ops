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
        with self.assertRaisesRegex(ValueError,"site clock"):
            act(a,t,"w","first")

    def test_reboot_or_expiry_during_execution(self):
        a,t = self.db,self.ticket
        self.assertEqual(act(a,t,"w","first"),"claimed")
        with patch("recovery_fence.boot",return_value="new boot"):
            with self.assertRaisesRegex(ValueError,"site clock"):
                act(a,t,"w","first",self.answer(t))
            with self.assertRaisesRegex(ValueError,"site clock"):
                govern(a,1)
        with patch("recovery_fence.monotonic_ns",return_value=t["expires"]):
            self.assertEqual(act(a,t,"w","first",self.answer(t)),"expired")

    def test_clock_before_grant_cannot_claim(self):
        at = history(self.db)[-1]["at"]
        with patch("recovery_fence.monotonic_ns",return_value=at-1):
            with self.assertRaisesRegex(ValueError,"site clock"):
                act(self.db,self.ticket,"early","first")
        self.assertEqual(len(history(self.db)),1)

    def test_restored_control_file_and_missing_witness(self):
        from shutil import copyfile
        import sqlite3
        from recovery_fence import witness
        a,t = self.db,self.ticket
        self.assertEqual(act(a,t,"w","first"),"claimed")
        old = a.with_suffix(".prior")
        copyfile(a,old)
        self.assertEqual(act(a,t,"w","first",self.answer(t)),"verified")
        copyfile(old,a)
        with self.assertRaisesRegex(ValueError,"stale authority"):
            act(a,t,"w","first",self.answer(t))
        with self.assertRaisesRegex(ValueError,"stale authority"):
            govern(a,1)
        witness(a).unlink()
        with self.assertRaises(sqlite3.OperationalError):
            history(a)
        self.assertFalse(witness(a).exists())

    def test_incomplete_authority_transaction(self):
        from recovery_fence import transaction
        with self.assertRaises(RuntimeError),transaction(self.db) as db:
            db.execute("DELETE FROM state")
            raise RuntimeError("abort")
        self.assertEqual(act(self.db,self.ticket,"w","first"),"claimed")
