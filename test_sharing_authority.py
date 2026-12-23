from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Barrier
from unittest import TestCase

from recovery_fence import history,witness
import sharing_authority as store
from sharing_control import Pair
from sharing_control_review import verify_book
from sharing_evidence import table,replay,load
from sharing_gate import decode
from sharing_repeat import denied_table
from watch_evidence import followup


class Durable(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)/"lab.db"
        self.run = "rehearsal"
        store.create(self.path,self.run)

    def test_one_result_per_ticket(self):
        p,k = self.path,self.run
        a = store.claim(p,k,"primary",0)
        t = store.issue(p,k,a)
        store.accept(p,k,t)
        self.assertRaises(ValueError,store.accept,p,k,t)
        self.assertRaises(ValueError,store.issue,p,k,a)
        store.retire(p,k,a,1)
        old = store.issue(p,k,a)
        b = store.claim(p,k,"backup",1)
        self.assertRaises(ValueError,store.accept,p,k,old)
        self.assertRaises(ValueError,store.retire,p,k,a,2)
        self.assertRaises(ValueError,store.retire,p,k,b,1)
        store.retire(p,k,b,2)
        self.assertEqual(store.issue(p,k,b)["sequence"],3)

    def test_competing_claims(self):
        start = Barrier(2)
        def claim(name):
            start.wait(5)
            try:
                return store.claim(self.path,self.run,name,0)
            except ValueError as exc:
                self.assertEqual(str(exc),"lost takeover race")
        with ThreadPoolExecutor(2) as pool:
            winners = list(filter(bool,pool.map(claim,["a","b"])))
        self.assertEqual(len(winners),1)
        self.assertEqual(store.inspect(self.path,self.run)["owner"],winners[0]["owner"])

    def test_kill_before_commit(self):
        p,k = self.path,self.run
        a = store.claim(p,k,"primary",0)
        ticket = store.issue(p,k,a)
        store.begin(p,k)
        program = ("import os,sys,sharing_authority as s; p,k=sys.argv[1:];"
                   "s.finish(p,k,s.receipt(k),before_commit=lambda:os._exit(76))")
        proc = subprocess.run([sys.executable,"-B","-c",program,str(p),k],cwd=Path(__file__).parent,timeout=45)
        self.assertEqual(proc.returncode,76)
        self.assertEqual(store.inspect(p,k)["phase"],"pending")
        self.assertRaises(ValueError,store.accept,p,k,ticket)
        store.retire(p,k,a,1)
        self.assertRaises(ValueError,store.issue,p,k,a)
        self.assertRaises(ValueError,store.finish,p,k,store.receipt("other"))
        self.assertEqual(store.finish(p,k,store.receipt(k)),"recorded")
        self.assertEqual(store.finish(p,k,store.receipt(k)),"already-recorded")
        self.assertEqual([r["action"] for r in history(p)].count("finish"),1)
        self.assertRaises(ValueError,store.issue,p,k,a)

    def test_partial_rollback_or_loss(self):
        p,k = self.path,self.run
        snapshot = p.with_suffix(".old")
        shutil.copyfile(p,snapshot)
        store.begin(p,k)
        store.finish(p,k,store.receipt(k))
        shutil.copyfile(snapshot,p)
        self.assertRaisesRegex(ValueError,"stale authority",store.inspect,p,k)
        witness(p).unlink()
        self.assertRaises(sqlite3.Error,store.claim,p,k,"retry",0)
        self.assertFalse(witness(p).exists())
        self.assertRaises(FileExistsError,store.create,p,k)

    def test_import(self):
        p,k = self.path.with_suffix(".replacement"),self.run
        self.assertRaises(ValueError,store.create,p,k,imported=store.receipt("wrong"))
        self.assertFalse(p.exists())
        store.create(p,k,imported=store.receipt(k))
        self.assertRaises(ValueError,store.inspect,p,"wrong")
        lease = store.claim(p,k,"replacement",0)
        self.assertRaises(ValueError,store.issue,p,k,lease)

    def test_primary_lost_after_commit(self):
        pair = Pair(self.path.parent/"standby",self.run)
        self.addCleanup(pair.close)
        pair.connect(table(replay(load())),denied_table())
        for event in followup()["result"]["events"]:
            d = pair.observe(decode(event["rows"]),event["now"])
            self.assertEqual(d,event["decision"])
            if d["action"]=="open":
                pair.accept()
            elif d["action"]=="drain":
                pair.retire(event["receipt"])
        book = pair.report()
        self.assertEqual(verify_book(book,self.run),store.receipt(self.run))
        book["trail"][-1]["state"]["reader"] = 9
        self.assertRaises(ValueError,verify_book,book,self.run)
