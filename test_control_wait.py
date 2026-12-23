from contextlib import closing
from tempfile import TemporaryDirectory
from unittest import TestCase

from assistant_drill import Desk
from capacity_plan import MS,acquire
from control_wait import Writer,schedules,WAYS
from lease_ledger import Ledger,SCOPE


class DelayedControl(TestCase):
    def test_real_writer_fences_old_scope(self):
        with TemporaryDirectory() as folder,closing(Desk(folder)) as desk:
            desk.configure(SCOPE,"v1")
            ledger = Ledger(desk)
            old = ledger.issue("previous",5000*MS)
            with closing(Writer(folder,old,40)) as writer:
                job = writer.pool.submit(writer.commit)
                released,(start,end) = job.result(timeout=10)
                self.assertGreaterEqual(end-start,40*MS)
                self.assertGreater(released,start)
            self.assertEqual(desk.snapshot(SCOPE),("v2",1,"manual",2,0))
            with self.assertRaises(PermissionError):
                acquire(ledger,"receiver")
            with self.assertRaises(PermissionError):
                ledger.read(old,"previous")

    def test_different_orders_on_equal_inputs(self):
        for site in ("a","b"):
            batches = list(schedules(55,site))
            self.assertEqual(len(batches),8)
            self.assertTrue(all(b["load"]=="manual" and b["manual"] for b in batches))
            for old,new in zip(batches[:4],batches[4:]):
                self.assertEqual(set(old["order"]),set(WAYS))
                self.assertEqual(old["order"],new["order"][::-1])
                self.assertEqual(old["delay"],new["delay"])
