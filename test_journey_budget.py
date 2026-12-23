from copy import deepcopy
import unittest

from journey_budget import Controller, Stop
from journey_questions import independent
from journey_review import check_budget


class Budget(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.proof = independent()["journey"]

    def setUp(self):
        self.flow = deepcopy(self.proof)
        self.lines = self.flow["lines"]
        self.start = self.flow["start"]
        self.controller = Controller(self.lines,self.start)

    def replay(self,i,epoch=None):
        event = self.flow["attempts"][i]
        step = event["step"]
        side = event["first"]["decision"]["route"]
        ledger = (self.flow["endpoints"][step-1]["logs"][side] if side else dict(grants=[],trace=[]))
        revision = (1,1,1,1,1,2,3,5)[i] if epoch is None else epoch
        self.controller.admit(self.lines[step-1],revision,event["first"]["allowed"],
                              event["first"]["start"]-1)
        return self.controller.finish(event,ledger,self.flow["prefix"])

    def test_policy_replay(self):
        for i in range(8):
            self.replay(i)
        restore = self.controller.retry_restore(self.flow["orders"],self.flow["first_restore"])
        self.flow["budget"] = dict(cap=self.controller.cap,decisions=self.controller.history,restore=restore)
        check_budget(self.flow,self.lines)
        with self.assertRaises(Stop):
            self.controller.retry_restore(self.flow["orders"],self.flow["first_restore"])

    def test_reserve_for_remaining_steps(self):
        self.controller = Controller(self.lines,self.start,extra=0)
        for i in range(3):
            self.replay(i)
        with self.assertRaisesRegex(Stop,"reserved"):
            self.replay(3)

    def test_stale_resume(self):
        for i in range(6):
            self.replay(i)
        with self.assertRaisesRegex(Stop,"authorization"):
            self.replay(6,2)
        self.replay(6,3)
        with self.assertRaisesRegex(Stop,"authorization"):
            self.replay(7,3)

    def test_unknown_consumption(self):
        for i in range(2):
            self.replay(i)
        self.flow["endpoints"][1]["logs"]["west"]["trace"].pop(3)
        with self.assertRaisesRegex(Stop,"ambiguous"):
            self.replay(2)
        with self.assertRaises(Stop):
            self.replay(2)

    def test_conflicting_receipt(self):
        self.flow["attempts"][0]["reply"]["orders"][0]["tracking"] = "another"
        with self.assertRaisesRegex(Stop,"identity"):
            self.replay(0)

    def test_budget_limits(self):
        with self.assertRaisesRegex(Stop,"budget"):
            self.controller.admit(self.lines[0],1,True,self.start+90_000_000_000)
        self.controller = Controller(self.lines,self.start,windows=2)
        self.replay(0)
        self.replay(1)
        with self.assertRaisesRegex(Stop,"budget"):
            self.replay(2)

    def test_no_auto_restore_for_optimizer_damage(self):
        for i in range(8):
            self.replay(i)
        self.flow["first_restore"][2]["fields"]["adam"] = False
        with self.assertRaisesRegex(Stop,"manual"):
            self.controller.retry_restore(self.flow["orders"],self.flow["first_restore"])
