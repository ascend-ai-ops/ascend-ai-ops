from dataclasses import asdict, replace
import json
import hashlib
import unittest

from tenant_drill import drill, JOB, HOST, evidence, reconcile, recover


class TenantDrill(unittest.TestCase):
    def test_interrupted_worker(self):
        result = drill()
        self.assertEqual((result["restored"], result["finished"], result["replayed"]), (6,12,2))

    def test_not_allowed(self):
        for order, auth in ((HOST, True), (JOB, False)):
            with self.assertRaises(PermissionError):
                recover(order, b"", {}, auth)

    def test_wrong_binding(self):
        raw = json.dumps(dict(order=asdict(JOB), step=6, weight=1.)).encode()
        known = dict(step=6, checkpoint=hashlib.sha256(raw).hexdigest())
        for order in [replace(JOB, tenant="red"), replace(JOB, volume="disk-A"),
                      replace(JOB, device="cpu-A"), replace(JOB, number="other")]:
            with self.assertRaises(ValueError):
                recover(order, raw, known, True)
        with self.assertRaises(ValueError):
            recover(JOB, raw+b" ", known, True)

    def test_independent_bill(self):
        rows = evidence(HOST)
        for k in rows:
            self.assertEqual(reconcile(HOST, {f:v for f,v in rows.items() if f!=k}), "pending")
            self.assertEqual(reconcile(HOST, {**rows, k:evidence(JOB)[k]}), "pending")
        for key in ("network", "storage", "compute"):
            bad = {**rows, "billing": {**rows["billing"], key:99}}
            self.assertEqual(reconcile(HOST, bad), "pending")
        self.assertEqual(reconcile(HOST, rows), "matched")
