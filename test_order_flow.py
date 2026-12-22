from contextlib import closing
import json
from tempfile import TemporaryDirectory
import unittest

from assistant_drill import Desk
from lease_ledger import Ledger, SCOPE
from order_flow import OrderFlow
from order_review import check_business
from lease_bill import match_epochs


class OrderTest(unittest.TestCase):
    def test_order_with_drill_ledger(self):
        with TemporaryDirectory() as folder, closing(Desk(folder)) as desk:
            desk.configure(SCOPE,"v1")
            ledger = Ledger(desk)
            flow = OrderFlow("unit")
            token = ledger.issue("a",10**10)
            flow.open(desk)
            for i in (1,2):
                ledger.commit(token,"a",i,bytes([i]))
            desk.incident(SCOPE,"alert","security-duty")
            flow.freeze(desk)
            ledger.close(token,"a")
            flow.healthy(desk,ledger)
            desk.incident(SCOPE,"alert","security-backup",True)
            flow.manual(desk,ledger)
            token = ledger.issue("b",10**10)
            flow.resumed(desk)
            for i in (3,4):
                ledger.commit(token,"b",i,bytes([i]))
            ledger.close(token,"b")
            d = dict(owners=["service","peer","a","b"],steps=ledger.receipts(),
                     leases=desk.control.execute("SELECT owner,epoch,closed FROM leases ORDER BY rowid").fetchall())
            flow.finish(desk,d)
            order = json.loads(json.dumps(d["order"]))
            check_business(order,d["steps"],d["leases"],"unit")
            meter = order["meter"]
            meter[2]["epoch"] = 5
            self.assertEqual(match_epochs(d["steps"],d["leases"],"unit",meter),"invalid")
            with self.assertRaises(ValueError):
                check_business(order,d["steps"],d["leases"],"unit")
