from contextlib import closing
from tempfile import TemporaryDirectory
from unittest import TestCase

from assistant_drill import Desk
from capacity_plan import ARMS,LOOK,design,policy,acquire
from capacity_review import ordered
from lease_ledger import Ledger,SCOPE
from relay_contract import stage


class Capacity(TestCase):
    def test_visibility(self):
        for case in design(123,"a"):
            self.assertEqual(set(case["order"]),set(ARMS))
            for arm in ARMS:
                with self.assertRaises(ValueError):
                    policy(arm,case["due"])
                self.assertIn(policy(arm,[t for t in case["due"] if t<LOOK]),ARMS)
        for series in ((1,1,3),(0,1,2),(1,3,2),(1,2,3.0)):
            with self.assertRaises(ValueError):
                ordered(*series)

    def test_policy_change_and_live_owner(self):
        for mode in ("manual","auto","awaiting_transfer"):
            with TemporaryDirectory() as folder,closing(Desk(folder)) as desk:
                desk.configure(SCOPE,"v1")
                ledger = Ledger(desk)
                old = ledger.issue("previous",5_000_000_000)
                stage(desk,"awaiting_transfer")
                with self.assertRaises(RuntimeError):
                    acquire(ledger,"early")
                self.assertEqual(desk.snapshot(SCOPE),("v1",1,"awaiting_transfer",2,0))
                ledger.close(old,"previous")
                if mode!="awaiting_transfer":
                    desk.change(SCOPE,"v2",mode=mode)
                    with self.assertRaises(PermissionError):
                        acquire(ledger,"worker")
                else:
                    acquire(ledger,"worker")
                    self.assertEqual(desk.current(SCOPE),("v1","auto",3))
                    with self.assertRaises(PermissionError):
                        acquire(ledger,"duplicate")

    def test_held_proposals(self):
        from capacity_plan import resolve
        from capacity_search import verify_seal
        seal = verify_seal()
        for arm,rule in seal["rules"].items():
            self.assertEqual(rule["budget"],9)
            t = rule["boundary"]
            stream = [t-60+i for i in range(60)]
            with self.assertRaises(ValueError):
                resolve(arm,seal["rules"],stream+[t])
            self.assertEqual(resolve(arm,seal["rules"],stream),rule["selected"]["plan"][1])
            self.assertEqual(resolve(arm,seal["rules"],stream[1:]),rule["selected"]["plan"][0])

    def test_calibration_age_and_identity(self):
        from capacity_cache import binding,valid_entry,TTL
        host = dict(cpu="model",boot="one",source={"worker":"a"},baseline=["first"])
        inputs = [host,"pid","commit","trial","quota"]
        key = binding(*inputs)
        entry = [key,90]
        self.assertTrue(valid_entry(entry,key,90+TTL-1))
        for when in (89,90+TTL,90+TTL+1):
            self.assertFalse(valid_entry(entry,key,when))
        for field in host:
            self.assertFalse(valid_entry(entry,binding(dict(host,**{field:"other"}),*inputs[1:]),95))
        for i in range(1,len(inputs)):
            changed = inputs.copy()
            changed[i] += "-new"
            self.assertFalse(valid_entry(entry,binding(*changed),95))
        self.assertFalse(valid_entry(None,key,92))

    def test_every_load_has_both_first_positions_and_both_trial_orders(self):
        from collections import Counter
        from capacity_cache import CACHE_ARMS
        for site in ("a","b"):
            trials = list(design(2026,site,CACHE_ARMS,rotate=True))
            self.assertEqual(len(trials),24)
            for load in ("quiet","peak","surge"):
                sample = Counter((j%4,case["order"][0]) for j,case in enumerate(trials) if case["load"]==load)
                self.assertEqual(sample,Counter((j,arm) for j in range(3) for arm in CACHE_ARMS))
            self.assertTrue(all(case["manual"]==(i%4==3) for i,case in enumerate(trials)))
