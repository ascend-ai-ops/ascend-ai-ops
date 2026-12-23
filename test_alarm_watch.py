from threading import Event
from unittest import TestCase
from urllib.error import HTTPError

from alarm_watch import Watch, WAIT_NS


class BoundedMonitor(TestCase):
    def setUp(self):
        self.watch = Watch()
        self.addCleanup(self.watch.close)

    def test_late_positive_cannot_change_decision(self):
        gate = Event()
        self.addCleanup(gate.set)
        def slow():
            gate.wait(3)
            return [1]
        row = self.watch.sample("first",slow)
        self.assertEqual(row["decision"],"timeout")
        self.assertGreaterEqual(row["at"]-row["due"],WAIT_NS)
        self.assertEqual(self.watch.sample("second",lambda: self.fail())["decision"],"busy")
        gate.set()
        late = self.watch.pending.result(timeout=2)
        self.assertGreater(late["end"],row["at"])
        self.assertEqual(row["decision"],"timeout")
        self.assertEqual(self.watch.sample("third",lambda: [0])["decision"],"missing")

    def test_errors_and_nonunique_sources(self):
        def down():
            raise HTTPError("local",502,"unavailable",{},None)
        for read,expected in [(down,"unavailable"),(lambda: [],"missing"),(lambda: [1,1],"missing"),
                              (lambda: [1],"responding")]:
            self.assertEqual(self.watch.sample("alarm",read)["decision"],expected)

    def test_internal_errors_are_not_classified_as_missing(self):
        with self.assertRaises(ValueError):
            self.watch.sample("alarm",lambda: int("not a sample"))
