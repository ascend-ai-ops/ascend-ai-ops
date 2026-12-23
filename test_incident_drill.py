from contextlib import closing
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from assistant_drill import Desk
from incident_drill import TARGET, drill


class IncidentTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.app = Desk(directory.name)
        self.admin = Desk(directory.name)
        self.addCleanup(self.app.close)
        self.addCleanup(self.admin.close)
        self.app.configure(TARGET, "v1", reviewers=("ops-duty","ops-reviewer"))
        self.app.open_request(TARGET, "job", "pump")

    def test_cross_domain(self):
        receipt = drill()
        self.assertEqual((receipt["restored"], receipt["replayed"], receipt["finished"]), (6, 2, 12))
        self.assertEqual(receipt["synthetic_bill"], ["pending", "matched"])
        self.assertEqual(receipt["tickets"], [("train-1","fresh"), ("west","repair")])

    def test_transition_after_prepare(self):
        deliver = self.app._deliver
        for action in ("manual", "revoke", "restore", "rollback"):
            with self.subTest(action=action):
                self.app.open_request(TARGET, action, "pump")

                def transition(*args):
                    self.assertEqual(self.admin.intent(TARGET, action)[2], "pending")
                    if action == "manual":
                        self.admin.change(TARGET, "v1", mode="manual")
                    elif action == "rollback":
                        self.admin.change(TARGET, "v2")
                        self.admin.change(TARGET, "v1")
                    else:
                        self.admin.change(TARGET, "v1", enabled=False)
                        if action == "restore":
                            self.admin.change(TARGET, "v1", enabled=True)
                    return deliver(*args)

                with patch.object(self.app, "_deliver", transition):
                    self.assertEqual(self.app.submit(TARGET, action), "hold")
                self.admin.change(TARGET, "v1", mode="auto", enabled=True)
                self.assertEqual(self.app.submit(TARGET, action), "hold")
                self.assertEqual(self.app.tool.execute("SELECT count(*) FROM tickets").fetchone(), (0,))

    def test_lost_receipt_before_two_incidents(self):
        with self.assertRaises(TimeoutError):
            self.app.submit(TARGET, "job", lost_reply=True)
        for alert in ("a", "b"):
            self.admin.incident(TARGET, alert, "ops-duty")
        self.admin.incident(TARGET, "a", "ops-reviewer", True)
        self.admin.change(TARGET, "v1", enabled=True)
        with self.assertRaises(PermissionError):
            self.app.reconcile(TARGET, "job")
        with self.assertRaises(PermissionError):
            self.admin.incident(TARGET, "b", "unknown", True)
        self.admin.incident(TARGET, "b", "ops-reviewer", True)
        epoch = self.admin.current(TARGET)[2]
        self.assertEqual(self.admin.incident(TARGET, "a", "ops-duty"), "duplicate")
        self.assertEqual(self.admin.current(TARGET)[2], epoch)
        self.assertEqual(self.app.submit(TARGET, "job"), "pending")
        self.assertEqual(self.app.reconcile(TARGET, "job"), "confirmed")
        self.assertEqual(self.app.reconcile(TARGET, "job"), "duplicate")
        self.assertEqual(self.app.tool.execute("SELECT count(*) FROM tickets").fetchone(), (1,))

    def test_rollout_does_not_clear_revocation_or_takeover(self):
        self.admin.change(TARGET, "v1", enabled=False, mode="manual")
        self.admin.change(TARGET, "v2")
        with self.assertRaises(PermissionError):
            self.app.open_request(TARGET, "other", "pump")
        self.admin.change(TARGET, "v1", enabled=True)
        with self.assertRaises(PermissionError):
            self.app.open_request(TARGET, "other", "pump")

    def test_operator_roster_is_project_scoped_and_durable(self):
        with TemporaryDirectory() as root:
            a,b,c,d = ("blue","train"),("red","train"),("blue","serve"),("blue","unassigned")
            with closing(Desk(root)) as desk:
                desk.configure(a,"v1",reviewers=("shift-lead","ops-duty"))
                desk.configure(b,"v1",reviewers=("other-tenant",))
                desk.configure(c,"v1",reviewers=("service-owner",))
                desk.configure(d,"v1")
                for scope in (a,b,c,d):
                    desk.incident(scope,"maintenance","ops-duty")
            with closing(Desk(root)) as desk:
                for scope,actor in ((a,"ops-duty"),(a,"unassigned-backup"),(a,"other-tenant"),
                                    (a,"service-owner"),(b,"shift-lead"),(d,"shift-lead")):
                    before = desk.snapshot(scope)
                    with self.subTest(scope=scope,actor=actor),self.assertRaises(PermissionError):
                        desk.incident(scope,"maintenance",actor,True)
                    self.assertEqual(desk.snapshot(scope),before)
                self.assertEqual(desk.incident(a,"maintenance","shift-lead",True),"resolved")
                self.assertEqual(desk.current(a),("v1","auto",3))
                for scope in (b,c,d):
                    with self.assertRaises(PermissionError):
                        desk.current(scope)

    def test_invalid_roster_cannot_configure_a_project(self):
        for reviewers in ("one-name",[""],[" ops"],[None]):
            with self.subTest(reviewers=reviewers),self.assertRaises(ValueError):
                self.app.configure(("other","project"),"v1",reviewers=reviewers)
