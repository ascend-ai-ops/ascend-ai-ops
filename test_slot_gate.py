import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock
from slot_gate import POLICY,Gate,qualified


class TestGate(unittest.TestCase):
    def test_last_slice_withdrawn(self):
        for withdraw in (False,True):
            gate = Gate("a")
            for i in range(5):
                self.assertEqual(gate.claim("a",i),"claimed")
                self.assertEqual(gate.claim("a",i),"denied")
            if withdraw:
                gate.cancel("a")
            self.assertEqual(gate.claim("a",5),"denied" if withdraw else "claimed")
            self.assertEqual(gate.claim("a",6),"denied")

    def test_scope_and_expiry(self):
        now = [1]
        gate = Gate("a",lambda:now[0])
        self.assertEqual(gate.claim("b",0),"denied")
        self.assertEqual(gate.claim("a",1),"denied")
        now[0] += 15_000_000_000
        self.assertEqual(gate.claim("a",0),"denied")

    def test_admission(self):
        desk = MagicMock()
        desk.snapshot.return_value = POLICY
        desk.control.execute.return_value.fetchone.return_value = (0,)
        readings = [dict(at=i,epoch=[i],failed=1,up=[1],online=[0],training=[1],free=[2,1,0]) for i in (5,6)]
        final = dict(name="frame-6",steady=True,plans=dict(deploy=dict(auto_apply=False)))
        order = SimpleNamespace(track=[final],free=lambda:[2,1,0],returning=0,readings=readings)
        self.assertTrue(qualified(order,desk,7))
        self.assertFalse(qualified(order,desk,10**9+6))
        order.returning = 1
        self.assertFalse(qualified(order,desk,7))
        order.returning = 0
        desk.snapshot.return_value = ("v1",1,"manual",5,0)
        self.assertFalse(qualified(order,desk,7))
