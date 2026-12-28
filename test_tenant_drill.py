from dataclasses import asdict, replace
import json
import hashlib
import unittest

from cut_review import fingerprint
from tenant_drill import drill, JOB, HOST, evidence, reconcile, reconcile_run, recover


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

    def run_records(self):
        scope = dict(order=asdict(JOB), run="lab-2", boot="boot-2", owner="42", epoch=5)
        target = dict(**scope, step=4, event="step-4", checkpoint_sha256="a"*64, order_sha256="b"*64,
                      lease="released", commit_ack_ns=10, exit_and_free_observed_ns=12, released_plan_start_ns=13)
        ids = dict(node_id="n2", device_id="core-3", allocation_id="lease-2")
        allocation = dict(**scope, **ids)
        common = dict(order=asdict(JOB), run=target["run"])
        settled = dict(**common, return_sha256=fingerprint(target))
        rows = dict(job=dict(**settled, state="finished"),
                    device=dict(**settled, **ids, state="released", receipt_id="return-2", network_due=2),
                    storage=dict(**common, state="retained", due=5),
                    billing=dict(**common, compute=0, storage=5, network=2))
        return target, allocation, rows

    def test_bound_device_release(self):
        target, allocation, rows = self.run_records()

        def check(assignment=allocation, **device):
            records = dict(rows, device=dict(rows["device"], **device))
            return reconcile_run(JOB, records, target=target, assignment=assignment)

        result = check()
        self.assertEqual(result["device_review"]["decision"], "matched")
        self.assertEqual(result["status"], "pending")
        self.assertIsNone(result["network_review"]["network_due"])
        self.assertEqual(reconcile(JOB, rows), "pending")
        mixed = evidence(JOB)
        mixed["device"]["run"] = "lab-1"
        self.assertEqual(reconcile(JOB, mixed), "pending")
        for bad in (check(None), check(dict(allocation, epoch=1)), check(run="lab-1"),
                    check(device_id="core-4"), check(allocation_id="lease-1"),
                    check(return_sha256=fingerprint(dict(target, owner="41")))):
            self.assertEqual(bad["status"], "pending")
            self.assertIsNone(bad["device_review"]["physical_release"])

    def test_network_charge_windows(self):
        target, allocation, rows = self.run_records()
        east = dict(path="east", start_ns=10, end_ns=20, bytes=4096, due=1)
        west = dict(path="west", start_ns=20, end_ns=30, bytes=4096, due=1)
        statement = dict(order=target["order"], run=target["run"], return_sha256=fingerprint(target),
                         allocation_id=allocation["allocation_id"], meter_id="egress-1", clock_id="clock-1",
                         tariff_id="lab-1", windows=[east, west])
        receipt = dict(statement, receipt_id="network-1", windows=[west, east])

        def check(network=statement, **changes):
            bill = dict(rows["billing"], network_receipt=dict(receipt, **changes))
            return reconcile_run(JOB, dict(rows, billing=bill), target=target, assignment=allocation, network=network)

        result = check()
        self.assertEqual(result["status"], "matched")
        self.assertEqual(result["network_review"]["metered_bytes"], 8192)
        self.assertEqual(result["network_review"]["windows"], [east, west])
        self.assertEqual(result["network_review"]["network_due"], 2)
        overlap = [east, dict(west, start_ns=19)]
        for bad in (check(None), check(run="lab-1"), check(clock_id="clock-2"),
                    check(windows=[dict(east, path="west"), west]),
                    check(windows=[east, dict(west, start_ns=21)]),
                    check(dict(statement, windows=overlap), windows=overlap),
                    check(windows=[dict(east, due=2), dict(west, due=0)])):
            self.assertEqual(bad["status"], "pending")
            self.assertIsNone(bad["network_review"]["network_due"])
            self.assertTrue(bad["device_review"]["physical_release"])
