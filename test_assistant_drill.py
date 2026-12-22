from tempfile import TemporaryDirectory
import unittest

from assistant_drill import Desk, drill


class RolloutTest(unittest.TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.app = Desk(d.name)
        self.addCleanup(self.app.close)
        self.a, self.b = ("one", "east"), ("two", "east")
        for scope in (self.a, self.b):
            self.app.configure(scope, "v1")
            self.assertEqual(self.app.open_request(scope, "job", "asset"), "/".join((*scope, "v1")))

    def test_late_reply_across_restart(self):
        self.assertEqual(drill()["tickets"], [("factory", "east", 1), ("factory", "west", 1)])

    def test_revocation_denies_retrieval_write_and_reconciliation(self):
        self.app.change(self.a, "v1", enabled=False)
        with self.assertRaises(PermissionError):
            self.app.open_request(self.a, "job2", "asset")
        with self.assertRaises(PermissionError):
            self.app.submit(self.a, "job")
        with self.assertRaises(PermissionError):
            self.app.reconcile(self.a, "job")
        self.assertEqual(self.app.submit(self.b, "job"), "confirmed")
        self.assertEqual(self.app.tool.execute("SELECT count(*) FROM tickets").fetchone(), (1,))

    def test_wrong_tenant_receipt(self):
        self.assertEqual(self.app.submit(self.b, "job"), "confirmed")
        with self.assertRaises(TimeoutError):
            self.app.submit(self.a, "job", True)
        with self.assertRaises(ValueError):
            self.app.confirm(self.a, "job", self.app.intent(self.b, "job")[3])
        self.assertEqual(self.app.intent(self.a, "job")[2], "pending")
        self.assertEqual(self.app.reconcile(self.a, "job"), "confirmed")

    def test_no_proof_no_resend(self):
        with self.app.control:
            self.app.control.execute("UPDATE intents SET status='pending'")
        self.assertEqual(self.app.reconcile(self.a, "job"), "manual_review")
        self.assertEqual(self.app.submit(self.a, "job"), "pending")
        self.assertEqual(self.app.tool.execute("SELECT count(*) FROM tickets").fetchone(), (0,))
