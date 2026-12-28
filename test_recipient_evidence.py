from contextlib import closing
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from recipient_book import Book
from recipient_evidence import COPY, study
from recipient_review import audit
from recipient_watch import verify


class ReceiverCopies(TestCase):
    @classmethod
    def setUpClass(cls):
        source = Path(__file__).with_name("examples") / ("recipient-watch-" + COPY[0] + ".json")
        cls.data = json.loads(source.read_bytes())

    def test_three_experiments(self):
        result = study()
        self.assertEqual(result["restoration"], dict(
            false_absences=["1/0", "1/1", "1/3", "1/5"], held=6, verified_absent=2,
            final_units=5, disputed=["1/1"], release=False))
        self.assertEqual(result["alerts"]["restored"], [["WorkOrderDispute", "desk"]])
        self.assertFalse(result["release"])

    def test_reject_inconsistent_trace(self):
        for key, path, value in [
            ("owners", [0, 1], "0" * 64),
            ("old_copy", ["result", "blocked"], False),
            ("fresh_copy", ["manifest", "rows", 0, 2], None),
            ("late", ["state", "units", 0, 3], 99),
            ("conflict", ["state", "phases", 1, 2], "posted"),
        ]:
            with self.subTest(key=key):
                record = deepcopy(self.data["recipient-flow"])
                target = record[key]
                for part in path[:-1]:
                    target = target[part]
                target[path[-1]] = value
                with self.assertRaises(ValueError):
                    audit(record, COPY[1], COPY[0])

    def test_scrape_recovery_requires_live_endpoint(self):
        frames = deepcopy(self.data["handoff-trace"])
        frames[-1]["up"] = [0]
        with self.assertRaises(ValueError):
            verify(frames)

    def test_partial_inventory_blocks_other_orders_and_prepared_retry(self):
        flow = self.data["recipient-flow"]
        first = flow["first"]
        probes = flow["known"]["probes"]
        with TemporaryDirectory() as root, closing(Book(Path(root)/"control", COPY[0], True)) as book:
            book.begin(flow["primary"], flow["orders"], flow["owners"][0][0])
            for order in flow["orders"]:
                book.claim(1, order[2])
            self.assertTrue(book.seal(1, first, flow["owners"][0][1]))
            self.assertEqual(book.observe(1, "1/0", probes[0]), "posted")
            self.assertEqual(book.observe(1, "1/4", probes[4]), "absent")

            def set_ticket(value):
                with book.db:
                    book.db.execute("UPDATE orders SET ticket=? WHERE epoch=1 AND id='1/0'", (value,))

            set_ticket(None)
            before = book.snapshot()
            self.assertEqual(book.observe(1, "1/2", probes[2]), "hold")
            self.assertEqual(book.decide("1/4", 1, first["seal"], "case-4", "cancel", "ops", "owner"), "denied")
            self.assertFalse(book.seal(1, first, flow["fresh_copy"]["origin"]))
            self.assertEqual(book.snapshot(), before)

            set_ticket(probes[0]["ticket"])
            self.assertEqual(book.observe(1, "1/2", probes[2]), "absent")
            self.assertEqual(book.decide("1/2", 1, first["seal"], "case-2", "retry", "ops", "owner"), "approved")
            retry = flow["recovered"]["probes"][0]["order"]
            book.begin(flow["successor"], [retry], flow["owners"][1][0])
            set_ticket(None)
            self.assertIsNone(book.claim(2, "1/2"))
            set_ticket(probes[0]["ticket"])
            with book.db:
                book.db.execute("DELETE FROM review WHERE id='1/2'")
            self.assertIsNone(book.claim(2, "1/2"))
            self.assertEqual(book.snapshot()["units"], before["units"])
