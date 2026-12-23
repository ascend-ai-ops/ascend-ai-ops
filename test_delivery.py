from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

from delivery_protocol import MODES,schedule
from engine_path import expected
from handoff_archive import FIRST,replay
from handoff_store import Ledger


class DeliveryTests(unittest.TestCase):
    def test_equal_work(self):
        rows = list(schedule(11))
        self.assertEqual(len(rows),96)
        for n in range(0,96,4):
            block = rows[n:n+4]
            self.assertEqual(len({(c["old"],c["train"],c["approval"]) for c in block}),1)
            self.assertEqual({c["mode"] for c in block},set(MODES))
        for label in MODES:
            revocations = [i%4 for i,row in enumerate(rows)
                           if row["mode"]==label and row["old"]=="revoke" and row["approval"]=="prompt"]
            self.assertEqual(sorted(revocations),list(range(4)))

    def test_cutoff_between_accept_and_commit(self):
        with TemporaryDirectory() as root:
            for mode in MODES:
                db = Ledger(Path(root)/mode,"scenario",["1/0"],mode)
                try:
                    self.assertEqual(db.sync,2)
                    with patch("handoff_store.clock",side_effect=[10,11,12]):
                        item = db.deliver("1/0",0,expected(0),12)
                    self.assertEqual(item["state"],"discard")
                    self.assertEqual(db.seal(),[])
                finally:
                    db.close()

    def test_retained_ledger(self):
        fixed,a,grant,b,stats = replay(*FIRST)
        self.assertEqual(stats["billable"],1152)
        self.assertEqual(stats["recovered"],370)
        self.assertEqual(stats["discarded_compute"],12)
        self.assertEqual(set(grant["keys"]) & {r[0] for r in a["accepted"]},set())
        self.assertNotEqual(a["boot"],b["boot"])

    def test_lane_parity(self):
        from delivery_lanes import lane_schedule,LANES
        rows = list(lane_schedule(12))
        self.assertEqual(len(rows),96)
        for n in range(0,96,4):
            batch = rows[n:n+4]
            self.assertEqual({c["mode"] for c in batch},set(LANES))
            self.assertEqual(len({(c["train"],c["old"],c["approval"]) for c in batch}),1)

    def test_paired_ledger(self):
        from handoff_archive import paired
        from handoff_review import source_review
        fixed,a,grant,b,stats = paired()
        self.assertEqual(stats["billable"],6144)
        self.assertEqual(stats["recovered"],1997)
        self.assertEqual(stats["modes"]["standby"]["priority_missed"],3)
        self.assertTrue(all(v["status"]=="reject" for v in stats["reviews"].values()))
        a["records"][0]["events"][0]["finished"] = 1
        with self.assertRaisesRegex(ValueError,"unverified commit"):
            source_review(fixed,a,fixed["commit"],fixed["run"],paired=True)
