from unittest import TestCase

from reentry_evidence import REV,RUN,load,replay,compare
from reentry_review import audit


class TestRecall(TestCase):
    def test_both_orders(self):
        d = load()
        reports = replay(d)
        self.assertFalse(compare(reports)["release"])
        for r in reports.values():
            self.assertEqual((r["charged"],r["late"]),(4,0))
            self.assertEqual(r["billing"],["pending","pending","matched","matched"])
            a,b = r["methods"]["slice"],r["methods"]["update"]
            self.assertEqual((a["after_stop"],b["after_stop"]),(11,0))
            self.assertEqual((a["steps"],b["steps"]),(16,5))
            self.assertLess(b["stop_wait_ns"],a["stop_wait_ns"])
            self.assertLess(b["completion_ns"],a["completion_ns"])
            self.assertGreater(b["confirmed_ns"],a["confirmed_ns"])
            for v in r["methods"].values():
                self.assertTrue(v["arrived_during"])
                self.assertGreater(v["service"]["calls"],0)
                self.assertLess(v["completion_ns"],v["confirmed_ns"])

    def test_reject_invalid_transfers(self):
        for field,mutate in [
            ("too early",lambda r:r.update(arrival=r["slice"]["steps"][3][1])),
            ("released before denial",lambda r:r.update(kill=r["slice"]["seen"])),
            ("new work",lambda r:r["slice"].update(denial="claimed")),
            ("different order",lambda r:r["customer"]["scope"].__setitem__(3,6)),
            ("wrong slot",lambda r:r["held"].update(training=[1])),
            ("billing drift",lambda r:r["after"].pop()),
            ("lost progress",lambda r:r["customer"]["model"].update(version=4)),
        ]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                d = load()["order-A"]
                mutate(d["reentry"]["rounds"][0])
                audit(d,REV,RUN+"-1","A")

    def test_fresh_telemetry(self):
        d = load()["order-B"]
        d["reentry"]["fresh"] = d["planning"]["readings"]
        with self.assertRaises(ValueError):
            audit(d,REV,RUN+"-1","B")
