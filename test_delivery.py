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
