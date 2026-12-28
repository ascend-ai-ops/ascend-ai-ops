import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from delivery_book import initialize_invoice, reconcile
from order_meter_delivery import PIN, RUN
from recovery_orders import read_pinned


class DeliveryBookTest(unittest.TestCase):
    def test_shared_tracking_cannot_select_a_winner_or_erase_previous_posts(self):
        data = json.loads(read_pinned(RUN, {"delivery": PIN})["delivery"])
        grants = data["grants"]
        conflict = {**grants, "4": grants["1"]}
        with TemporaryDirectory() as root:
            invoice = Path(root) / "invoice.db"
            initialize_invoice(invoice)
            orders, endpoint = data["orders"], data["endpoint"]
            blocked = reconcile(invoice, orders, conflict, endpoint)
            self.assertEqual(blocked, dict(actions=[[i, "hold"] for i in range(1, 5)], posted=[]))
            original = reconcile(invoice, orders, grants, endpoint)
            self.assertEqual(original, data["rounds"][0])
            dispute = reconcile(invoice, reversed(orders), conflict, endpoint)
            self.assertEqual(dispute["posted"], original["posted"])
            self.assertEqual(dispute["actions"], [[4, "disputed"], [3, "hold"], [2, "hold"], [1, "disputed"]])
