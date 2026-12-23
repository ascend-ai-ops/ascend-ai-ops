from tempfile import TemporaryDirectory
import unittest
from assistant_drill import Desk
from lease_ledger import Ledger, SCOPE


class LeaseTest(unittest.TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.desk = Desk(d.name)
        self.addCleanup(self.desk.close)
        self.desk.configure(SCOPE, "v1", reviewers=("ops-duty","ops-reviewer"))
        self.now = 0
        self.ledger = Ledger(self.desk, lambda: self.now)
        self.token = self.ledger.issue("a", 100)

    def test_deadline_and_owner(self):
        with self.assertRaises(PermissionError):
            self.ledger.commit(self.token, "b", 1, b"x")
        self.now = 100
        with self.assertRaises(PermissionError):
            self.ledger.commit(self.token, "a", 1, b"x")
        with self.assertRaises(RuntimeError):
            self.ledger.issue("b", 100)
        with self.assertRaises(PermissionError):
            self.ledger.close(self.token, "b")
        self.ledger.close(self.token, "a")
        self.ledger.issue("b", 100)
        self.assertEqual(self.ledger.receipts(), [])

    def test_stale_after_resolution(self):
        self.desk.incident(SCOPE, "event", "ops-duty")
        self.desk.incident(SCOPE, "event", "ops-reviewer", True)
        with self.assertRaises(PermissionError):
            self.ledger.read(self.token,"a")
        with self.assertRaises(PermissionError):
            self.ledger.commit(self.token, "a", 1, b"x")

    def test_compare_and_commit(self):
        args = (self.token, "a", 1, b"x")
        self.assertEqual(self.ledger.commit(*args), "committed")
        self.assertEqual(self.ledger.commit(*args), "duplicate")
        for n in (1,3):
            with self.assertRaises(ValueError):
                self.ledger.commit(self.token, "a", n, b"other")
        with self.desk.control:
            self.desk.control.execute("UPDATE progress SET payload=?", (b"damaged",))
        with self.assertRaises(ValueError):
            self.ledger.read(self.token,"a")
