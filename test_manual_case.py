from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from exhausted_review import digest
from manual_case import command, initialize, inspect
from recovery_fence import history


class CaseControls(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.db = Path(temp.name)/"case.db"
        body = dict(status="manual_review",release=False,origin="0"*64,accepted_batches=0,
                    reasons=[dict(site=k*64) for k in "abc"])
        self.scope = initialize(self.db,dict(body,case_id=digest(body)),"d"*32)

    def apply(self,version,actor,action,subject=""):
        return command(self.db,self.scope,version,actor,action,subject)

    def propose(self,n=0):
        self.assertEqual(self.apply(n,"operator","request_one_probe","e"*64),"proposed")
        return digest(inspect(self.db)["permit"])

    def test_scope_proposal_and_expiry(self):
        for candidate in ("0"*64,"c"*64,"short"):
            self.assertEqual(self.apply(0,"operator","request_one_probe",candidate),"invalid-site")
        self.assertEqual(command(self.db,"wrong",0,"operator","close_migration"),"stale")
        old = self.propose()
        self.assertEqual(self.apply(1,"operator","approve",old),"forbidden")
        self.assertEqual(self.apply(1,"reviewer","keep_hold"),"held")
        new = self.propose(2)
        self.assertNotEqual(old,new)
        self.assertEqual(self.apply(3,"reviewer","approve",old),"unbound")
        self.assertEqual(self.apply(3,"reviewer","approve",new),"approved")
        expiry = inspect(self.db)["permit"]["expires"]
        with patch("recovery_fence.monotonic_ns",return_value=expiry):
            self.assertEqual(self.apply(4,"worker-a","claim",new),"expired")

    def test_cancel_inflight_does_not_restore_budget(self):
        token = self.propose()
        self.assertEqual(self.apply(1,"reviewer","approve",token),"approved")
        self.assertEqual(self.apply(2,"worker-a","claim",token),"claimed")
        self.assertEqual(self.apply(3,"operator","keep_hold"),"held")
        self.assertEqual(self.apply(4,"worker-a","finish",token),"unbound")
        self.assertNotEqual(self.apply(4,"operator","request_one_probe","e"*64),"proposed")
        self.assertEqual(inspect(self.db)["remaining"],0)
        self.assertEqual(self.apply(4,"operator","close_migration"),"closed-by-operator")
        self.assertEqual(self.apply(5,"operator","request_one_probe","e"*64),"closed")

    def test_one_readonly_owner_and_rollback(self):
        token = self.propose()
        self.apply(1,"reviewer","approve",token)
        copyfile(self.db,self.db.with_suffix(".old"))
        with ThreadPoolExecutor(2) as pool:
            results = list(pool.map(lambda x:self.apply(2,x,"claim",token),("worker-a","worker-b")))
        self.assertEqual(sorted(results),["claimed","stale"])
        winner = inspect(self.db)["owner"]
        for actor,action in [("other","finish"),(winner,"restore"),("operator","lower_threshold"),
                             (winner,"download"),(winner,"charge")]:
            self.assertEqual(self.apply(3,actor,action,token),"forbidden")
        self.assertEqual(self.apply(3,winner,"finish",token),"invalid-receipt")
        record = dict(permit=token,scope=self.scope,site="e"*64,worker=winner,updates=1,result="f"*64)
        self.assertEqual(command(self.db,self.scope,3,winner,"finish",token,receipt=record),"reported")
        self.assertEqual(inspect(self.db)["phase"],"review_after_probe")
        self.assertEqual(len(history(self.db)),11)
        copyfile(self.db.with_suffix(".old"),self.db)
        with self.assertRaisesRegex(ValueError,"stale authority"):
            self.apply(2,winner,"claim",token)
