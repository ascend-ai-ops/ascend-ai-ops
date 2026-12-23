from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic_ns
import unittest
from unittest.mock import patch

from durable_budget import install, transaction
from journey_budget import Stop
from journey_ledger import initialize
from journey_policy_replay import evidence


class Durable(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.archive = evidence()

    def setUp(self):
        self.flow = deepcopy(self.archive)
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.file = Path(directory.name)/"order.db"
        self.lines = self.flow["lines"]
        self.run = self.lines[0]["run"]
        initialize(self.file,self.lines)
        install(self.file,self.lines,self.flow["start"],self.flow["prefix"])

    def tx(self):
        return transaction(self.file,self.run)

    def reserve(self):
        with self.tx() as db:
            return db.reserve(1,self.lines[0]["event"],1,True,self.flow["start"]+1)

    def test_contended_dispatch_and_unresolved_hold(self):
        item = self.reserve()
        def contender(pid):
            try:
                with self.tx() as db:
                    db.claim(item,pid)
                return pid
            except Stop:
                return None
        with patch("durable_budget.monotonic_ns",return_value=item["tick"]+1):
            with ThreadPoolExecutor(2) as pool:
                winners = list(filter(None,pool.map(contender,[123,456])))
        self.assertEqual(len(winners),1)
        with self.tx() as db:
            self.assertEqual(db.status()["phase"],"dispatched")
            self.assertEqual(db.status()["held"],self.lines[0]["size"])
            self.assertEqual(db.status()["available"],db.c.cap-self.lines[0]["size"])
            with self.assertRaises(Stop):
                db.settle(item,None,{})
            with self.assertRaises(Stop):
                db.claim(item,winners[0])
            with self.assertRaises(Stop):
                db.observe(item,579-winners[0],dict(reply=None))
        with self.assertRaises(Stop):
            self.reserve()

    def test_resume_consumption_from_independent_evidence(self):
        item = self.reserve()
        event = self.flow["attempts"][0]
        ledger = self.flow["endpoints"][0]["logs"]["east"]
        receipt = dict(intent=item,reply=event["reply"])
        with patch("durable_budget.monotonic_ns",return_value=item["tick"]+1),self.tx() as db:
            db.claim(item,9)
        with self.tx() as db:
            db.observe(item,9,dict(event,reply=None))
        for evidence_row in (None,dict(receipt,intent=dict(item,n=3))):
            with self.assertRaises(Stop), self.tx() as db:
                db.settle(item,evidence_row,ledger)
        with self.assertRaisesRegex(RuntimeError,"crash"),self.tx() as db:
            db.settle(item,receipt,ledger)
            raise RuntimeError("crash")
        with self.tx() as db:
            self.assertEqual(db.status()["phase"],"observed")
            self.assertEqual(db.settle(item,receipt,ledger),"advance")
        with self.tx() as db:
            self.assertEqual(db.status()["phase"],"idle")
            self.assertEqual(db.status()["available"],db.c.cap-self.lines[0]["size"])
            self.assertEqual(db.events,[event])
            with self.assertRaises(Stop):
                db.settle(item,receipt,ledger)

    def test_authority_and_history(self):
        self.reserve()
        with self.assertRaises(Stop),transaction(self.file,"other"):
            pass
        with patch("durable_budget.boot",return_value="different boot"),self.assertRaises(Stop),self.tx():
            pass
        with self.tx() as db:
            db.db.execute("DELETE FROM slots")
        with self.assertRaises(Stop),self.tx():
            pass
