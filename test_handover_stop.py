from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase

from assistant_drill import Desk
from handover_stop import install,request,project,resolve
from lease_ledger import Ledger,SCOPE


class StopOrder(TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.desk = Desk(self.root)
        self.addCleanup(self.desk.close)
        self.desk.configure(SCOPE,"v1",reviewers=("ops-duty","shift"))
        self.desk.open_request(SCOPE,"old","pump")
        self.log = Ledger(self.desk)
        self.token = self.log.issue("worker",60_000_000_000)
        for n in (1,2):
            self.log.commit(self.token,"worker",n,b"stored")

    def test_queue_alone_leaves_the_old_step_and_ticket_open(self):
        # A durable queue not included in the write transaction cannot acknowledge revocation.
        with closing(sqlite3.connect(self.root/"intent.db")) as db,db:
            db.execute("CREATE TABLE intents AS SELECT 'takeover' AS kind")
        with closing(Desk(self.root)) as stale:
            self.assertEqual(Ledger(stale).commit(self.token,"worker",3,b"computed"),"committed")
            self.assertEqual(stale.submit(SCOPE,"old"),"confirmed")

    def test_ack_survives_projection_failure_and_requires_review(self):
        desk = self.desk
        with closing(Desk(self.root)) as prior:
            install(self.root,desk,"trial")
            with self.assertRaises(PermissionError):
                prior.current(SCOPE)
        with closing(sqlite3.connect(self.root/"control.db")) as busy:
            busy.execute("BEGIN IMMEDIATE")
            self.assertEqual(request(self.root,"trial"),"held")
            busy.rollback()
        with closing(Desk(self.root)) as stale:
            self.assertEqual(stale.snapshot(SCOPE),("v1",1,"auto",1,0))
            with self.assertRaises(PermissionError):
                Ledger(stale).commit(self.token,"worker",3,b"computed")
            with self.assertRaises(PermissionError):
                stale.submit(SCOPE,"old")
            self.assertEqual(stale.tool.execute("SELECT COUNT(*) FROM tickets").fetchone(),(0,))
        self.assertEqual(len(self.log.receipts()),2)
        self.assertEqual(request(self.root,"trial"),"duplicate")
        with self.assertRaises(PermissionError):
            request(self.root,"different")
        for result in ("applied","duplicate"):
            self.assertEqual(project(desk,"trial"),result)
        desk.change(SCOPE,"v2",mode="manual")
        with self.assertRaises(PermissionError):
            resolve(desk,"trial")
        with self.assertRaises(PermissionError):
            desk.incident(SCOPE,"alert","ops-duty",True)
        desk.incident(SCOPE,"alert","shift",True)
        resolve(desk,"trial")
        with self.assertRaises(PermissionError):
            self.log.issue("b",100)
        self.log.close(self.token,"worker")
        desk.change(SCOPE,"v1",mode="auto")
        self.assertEqual(request(self.root,"trial"),"duplicate")
        with self.assertRaises(PermissionError):
            self.log.commit(self.token,"worker",3,b"late")
        new = self.log.issue("next",10**10)
        self.assertEqual(self.log.commit(new,"next",3,b"new"),"committed")
        self.assertEqual(desk.submit(SCOPE,"old"),"hold")

    def test_older_transaction_must_finish_before_ack(self):
        install(self.root,self.desk,"trial")
        started = Event()
        def hold():
            started.set()
            return request(self.root,"trial")
        with ThreadPoolExecutor(1) as pool:
            with self.desk.control as db:
                db.execute("BEGIN IMMEDIATE")
                self.desk.current(SCOPE)
                ack = pool.submit(hold)
                self.assertTrue(started.wait(1))
                self.assertFalse(ack.done())
            self.assertEqual(ack.result(timeout=3),"held")
        with self.assertRaises(PermissionError):
            self.log.read(self.token,"worker")

    def test_missing_file_fails_closed(self):
        install(self.root,self.desk,"trial")
        self.desk.close()
        (self.root/"operator.db").unlink()
        with self.assertRaises(PermissionError):
            Desk(self.root)
        with self.assertRaises(sqlite3.OperationalError):
            request(self.root,"trial")

    def test_stale_policy_cannot_revive_prior_permission(self):
        install(self.root,self.desk,"trial")
        request(self.root,"trial")
        self.desk.configure((SCOPE[0],"west"),"v1")
        self.desk.open_request((SCOPE[0],"west"),"old","valve")
        self.assertEqual(self.desk.submit((SCOPE[0],"west"),"old"),"confirmed")
        self.desk.change(SCOPE,"v2",mode="manual")
        self.desk.change(SCOPE,"v1",mode="auto")
        with self.assertRaises(PermissionError):
            self.desk.open_request(SCOPE,"other","pump")
        with self.assertRaises(PermissionError):
            project(self.desk,"trial")
        with self.desk.control as db:
            db.execute("DELETE FROM bound_stop")
        with self.assertRaises(PermissionError):
            self.desk.current(SCOPE)

    def test_pending_tool_intent_rechecks_interrupted_stop(self):
        install(self.root,self.desk,"trial")
        send = self.desk._deliver
        def paused(*args):
            self.assertEqual(self.desk.intent(SCOPE,"old")[2],"pending")
            request(self.root,"trial")
            return send(*args)
        self.desk._deliver = paused
        self.assertEqual(self.desk.submit(SCOPE,"old"),"hold")
        self.assertFalse(self.desk.tool.execute("SELECT * FROM tickets").fetchall())
