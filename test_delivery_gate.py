import unittest
from delivery_gate import Gate,BACKUP_TTL,MIN_BYTES,TTL,readings
from slot_protocol import sha


class TestGate(unittest.TestCase):
    def frame(self,n,**changes):
        probe = dict(at=1,space=MIN_BYTES,mtu=1500,fs="a",partitions=["a","a"],
                     scope=sha(["x",n]),free=1,prior=48)
        return dict(dict(order="x",epoch=n,command=None,up=1,probe=probe,
                         observed=readings(n,probe)),**changes)

    def test_recovery_and_manual(self):
        gate = Gate("x")
        self.assertEqual(gate.apply(1,self.frame(1),2)["reason"],"recovering")
        self.assertEqual(gate.apply(2,self.frame(2),2)["mode"],"borrow")
        with self.assertRaisesRegex(ValueError,"stale admission"):
            gate.apply(2,self.frame(2),2)
        self.assertEqual(gate.apply(3,self.frame(3,command=[1,"pin-priority"]),2)["mode"],"dedicated")
        self.assertFalse(gate.apply(4,self.frame(4,command=[1,"auto"]),2)["applied"])
        self.assertEqual(gate.apply(5,self.frame(5,command=[2,"auto"]),2)["mode"],"shared")
        self.assertEqual(gate.apply(6,self.frame(6),TTL+1)["reason"],"unobserved")
        self.assertEqual(gate.apply(7,self.frame(7),3)["streak"],1)
        frame = self.frame(8)
        frame["probe"]["prior"] = 31
        frame["observed"] = readings(8,frame["probe"])
        self.assertEqual(gate.apply(8,frame,3)["reason"],"protect")
        frame = self.frame(9)
        frame["probe"]["partitions"][0] = "other"
        self.assertEqual(gate.apply(9,frame,3)["reason"],"no-headroom")

    def test_one_reserve_and_denials(self):
        gate = Gate("x")
        for n,why in enumerate(("expired","withdrawn","unobserved","reserve","spent"),1):
            frame = self.frame(n,up=0,observed={})
            token = sha(["x","one"])
            frame["fallback"] = dict(permit=token,withdrawn=n==2,match=n!=3,
                                     challenge=sha(["x",n,frame["probe"]]),at=1)
            tick = BACKUP_TTL+1 if n==1 else 2
            self.assertEqual(gate.apply(n,frame,tick)["reason"],why)
