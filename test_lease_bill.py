from dataclasses import replace
import hashlib
import json
from pathlib import Path
import unittest
from lease_bill import Line, settle
from lease_review import audit

RUN = "51049161102"
REVISION = "e6ea8cf07fedeae390ae02bc5306cb0696c05318"


class BillTest(unittest.TestCase):
    def setUp(self):
        raw = (Path(__file__).parent/"examples"/f"lease-{RUN}.json").read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), "121bfad0546e9c72c41a191885f2946c52ad9577adb3ff12281e0c4c3410b024")
        self.data = json.loads(raw)
        a,b = [entry[0] for entry in self.data["leases"]]
        self.lines = [Line(f"L{i}", "blue", "train-1", RUN, i, a if i<=3 else b, 1)
                      for i in range(1,7)]
        self.extra = replace(self.lines[3], event="lost", owner=a)
        self.credit = replace(self.extra, event="credit", units=-1, reverses="lost")

    def check(self, rows):
        return settle(self.data, REVISION, RUN, rows)

    def test_late_correction_and_replay(self):
        self.assertEqual(self.check(self.lines[:-1]), "pending")
        self.assertEqual(self.check(self.lines+[self.extra]), "pending")
        self.assertEqual(self.check(self.lines+[self.credit]), "pending")
        self.assertEqual(self.check(self.lines+[self.credit, self.extra]*2), "matched")
        self.assertEqual(self.check(self.lines+[self.extra, self.credit,
                                     replace(self.credit,event="double")]), "conflict")

    def test_same_total_wrong_work(self):
        self.assertEqual(self.check(self.lines[:3]+[self.extra]+self.lines[4:]), "pending")
        self.assertEqual(self.check(self.lines+[replace(self.lines[0],step=2)]), "conflict")
        for change in (dict(run="other"),dict(tenant="other"),dict(order="other"),dict(units=True)):
            self.assertEqual(self.check(self.lines+[replace(self.extra, **change)]), "invalid")

    def test_raw_actor_receipts(self):
        self.assertEqual(audit(self.data, REVISION), dict(computed=7, effective=6,
                         rejected=6, logical_units=6, release=False))
        for key in ("events","steps","leases"):
            with self.assertRaises(ValueError):
                audit(dict(self.data, **{key:self.data[key][:-1]}), REVISION)
        self.data["restored"]["exact_matches"] -= 1
        with self.assertRaises(ValueError):
            audit(self.data, REVISION)
