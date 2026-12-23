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
            desk.configure(SCOPE,"v1", reviewers=("ops-duty","ops-reviewer"))
            ledger = Ledger(desk)
            flow = OrderFlow("unit")
            token = ledger.issue("a",10**10)
            flow.open(desk)
            for i in (1,2):
                ledger.commit(token,"a",i,bytes([i]))
            desk.incident(SCOPE,"alert","ops-duty")
            flow.freeze(desk)
            ledger.close(token,"a")
            flow.healthy(desk,ledger)
            desk.incident(SCOPE,"alert","ops-reviewer",True)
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
            order["incidents"][0][3:] = ["security-duty","security-backup"]
            with self.assertRaises(ValueError):
                check_business(order,d["steps"],d["leases"],"unit")
            order["incidents"][0][3:] = ["ops-duty","ops-reviewer"]
            meter = order["meter"]
            meter[2]["epoch"] = 5
            self.assertEqual(match_epochs(d["steps"],d["leases"],"unit",meter),"invalid")
            with self.assertRaises(ValueError):
                check_business(order,d["steps"],d["leases"],"unit")

class OrderEvidence(unittest.TestCase):
    def setUp(self):
        from pathlib import Path
        import hashlib
        from order_review import audit
        raw = (Path(__file__).parent / "examples" / "order-51077227292.json").read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), "c09c449dd8cac040cbf4627b9f710e52125f3c9f33e14867b289faf868fbc0b6")
        self.data = json.loads(raw)
        self.verify = lambda: audit(self.data, "ddd56d3f131496dfea869ee2b0b461217b002cea", "51077227292-1")

    def test_replay(self):
        result = self.verify()
        self.assertEqual(result["billing"], ["pending","pending","matched","matched"])
        self.assertEqual(result["training_units"], 4)
        self.assertEqual(result["ticket_count"], 3)
        self.assertFalse(result["release"])

    def test_cross_domain_substitutions(self):
        d = self.data
        order = d["order"]
        for obj,key,value in [
                (d["leases"][1],1,3),
                (order["events"][3],"at",d["admitted_ns"]-1),
                (order["events"][3]["results"],0,"issued"),
                (order["events"][4]["snapshot"],2,"auto"),
                (order["incidents"][0],4,"security-duty"),
                (order["tickets"][1],2,"train-1"),
                (order["intents"][2],5,"confirmed"),
                (order["meter"][2],"epoch",5),
                (order["meter"][4]["line"],"run","stale"),
                (order["meter"][4]["line"],"tenant","red"),
                (order["meter"][5]["line"],"reverses","replacement"),
                (order["outcomes"],0,"matched")]:
            old = obj[key]
            with self.subTest(key=key,value=value):
                obj[key] = value
                with self.assertRaises(ValueError):
                    self.verify()
                obj[key] = old
