from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from delivery_book import expect, initialize, reconcile, save
from delivery_review import audit
from delivery_trial import PAYLOAD, run


class Recovery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = run()

    def test_receipts(self):
        d = self.data
        self.assertEqual(audit(d,d["commit"],d["run"]),dict(consumed=4,complete=2,held=2,
                         duplicate_denials=4,new_on_replay=0,release=False))

    def test_wrong_tags_and_late_dispute(self):
        orders = deepcopy(self.data["orders"])
        grants,endpoint = self.data["grants"],deepcopy(self.data["endpoint"])
        with TemporaryDirectory() as root:
            client,invoice = Path(root)/"client",Path(root)/"invoice"
            initialize(client,invoice)
            first = orders[0]
            expect(client,1,first["tracking"],first["expected"],first["size"])
            with self.assertRaises(ValueError):
                save(client,1,grants["4"],PAYLOAD.read_bytes())
            with self.assertRaises(ValueError):
                save(client,1,grants["1"],PAYLOAD.read_bytes()[:4096])
            orders[0]["stored"],orders[3]["stored"] = orders[3]["stored"],orders[0]["stored"]
            self.assertEqual(reconcile(invoice,orders,grants,endpoint)["posted"],[])
            orders = deepcopy(self.data["orders"])
            posted = reconcile(invoice,orders,grants,endpoint)["posted"]
            endpoint["trace"].append(endpoint["trace"][2])
            orders[3]["stored"] = None
            review = reconcile(invoice,orders,grants,endpoint)
            self.assertEqual(review["posted"],posted)
            self.assertEqual(review["actions"],[[1,"disputed"],[2,"hold"],[3,"hold"],[4,"disputed"]])


class DeliveryArchive(unittest.TestCase):
    def test_evidence_and_forged_delivery(self):
        from hashlib import sha256
        import json
        raw = Path(__file__).with_name("examples").joinpath("delivery-51308475342.json").read_bytes()
        self.assertEqual(sha256(raw).hexdigest(),"ac35885ecca7e261dee77645460e2df85c7b6768d7900f457c56eb4a4fad128f")
        report = json.loads(raw)
        check = lambda d:audit(d,"08d90794f810675035d99660ac76ca1fe3c25719","51308475342")
        self.assertEqual(check(report)["complete"],2)
        for keys,value in [
                (("requests",1,0,"server"),0),(("requests",2,0,"reply",1),44582),
                (("requests",3,0,"client"),0),(("requests",1,1,"reply",0),200),
                (("endpoint","trace",2,1),"duplicate"),(("endpoint","grants",0,2),1),
                (("orders",0,"stored","tracking"),report["grants"]["4"]),
                (("orders",1,"stored"),report["orders"][0]["stored"]),
                (("orders",3,"stored"),None),(("rounds",1,"actions",0,1),"posted"),
                (("rounds",0,"actions",1,1),"posted"),(("rounds",1,"posted"),[])]:
            with self.subTest(keys=keys):
                altered = deepcopy(report)
                dst = altered
                for k in keys[:-1]:
                    dst = dst[k]
                dst[keys[-1]] = value
                with self.assertRaises(ValueError):
                    check(altered)
