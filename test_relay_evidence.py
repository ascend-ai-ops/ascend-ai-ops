from contextlib import closing
from tempfile import TemporaryDirectory
from unittest import TestCase

from assistant_drill import Desk
from lease_ledger import Ledger,SCOPE
from relay_contract import accept,stage
from relay_evidence import read,study,TRIALS
from relay_review import audit


class TransferEvidence(TestCase):
    def test_coverage_is_not_retroactive(self):
        rows = study()
        self.assertEqual([k for k,v in rows.items() if v["versioned"]],["guarded"])
        self.assertEqual([k for k,v in rows.items() if "reserved_ns" in v],["standby","guarded"])
        for row in rows.values():
            self.assertEqual(row["estimated_ns"],sum(row["parts_ns"].values()))
            self.assertEqual([row["net_old"],row["net_new"],row["duplicate_units"]],[2,2,0])
            self.assertFalse(row["release"])

    def test_historical_orders_cannot_create_a_lease(self):
        for _,number,sha,digest in TRIALS[:3]:
            data = read(number,digest)
            with self.subTest(number=number),TemporaryDirectory() as root,closing(Desk(root)) as desk:
                desk.configure(SCOPE,"v1")
                stage(desk,"awaiting_transfer")
                ledger = Ledger(desk)
                with self.assertRaisesRegex(PermissionError,"unversioned"):
                    accept(ledger,data["source"],data["screen"]["machine"],data["grant"],[],
                           sha,number+"-1",data["target"]["owner"])
                self.assertEqual(desk.snapshot(SCOPE),("v1",1,"awaiting_transfer",2,0))
                self.assertFalse(ledger.receipts())

    def test_reject_inconsistent_transfer(self):
        _,number,sha,digest = TRIALS[-1]
        for keys,value in (
                (("target","policies",0,2),"manual"),
                (("target","policies",1,0),"v2"),
                (("source","policy",2),"auto"),
                (("grant","source"),"0"*64),
                (("screen","active_leases"),1),
                (("target","readback",0,"digest"),"f"*64),
                (("target","clocks","step3",0),1),
                (("target","meter",5,"line","units"),1),
                (("target","balance",0),"matched")):
            row = read(number,digest)
            obj = row
            for key in keys[:-1]:
                obj = obj[key]
            self.assertNotEqual(obj[keys[-1]],value)
            obj[keys[-1]] = value
            with self.subTest(keys=keys),self.assertRaises(ValueError):
                audit(row,sha,number+"-1",warm=True,standby=True)
