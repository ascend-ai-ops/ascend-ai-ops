from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from engine_path import expected
from handoff_interruption import audit,run,sample
from handoff_pair import pair,reconcile


class PairTest(unittest.TestCase):
    def test_restarts(self):
        inputs,order = sample()
        trace = run(inputs,order)
        self.assertEqual(audit(trace,inputs,order)["verified_reopens"],4)
        trace[3]["visible"] = True
        with self.assertRaisesRegex(ValueError,"partial exposure"):
            audit(trace,inputs,order)

    def test_partition_ownership_and_lost_witness(self):
        keys = ["1/0","1/1"]
        with TemporaryDirectory() as root:
            with pair(root,"a","x",keys,True) as stores:
                with self.assertRaisesRegex(ValueError,"not granted"):
                    stores[0].deliver("1/0",0,expected(0),None)
                stores[1].deliver("1/0",0,expected(0),None)
                stores[0].seal()
                stores[1].seal()
                with self.assertRaisesRegex(ValueError,"mixed attempts"):
                    reconcile(stores,"a","y",keys)
                with stores[1].db:
                    stores[1].db.execute("UPDATE proof SET completed=1")
                with self.assertRaisesRegex(ValueError,"invalid completion"):
                    reconcile(stores,"a","x",keys)
            with self.assertRaisesRegex(ValueError,"mixed orders"),pair(root,"a","y",keys):
                pass
            Path(root,"priority.db").unlink()
            with self.assertRaisesRegex(ValueError,"missing"),pair(root,"a","x",keys):
                pass
            self.assertFalse(Path(root,"priority.db").exists())

    def test_unconfirmed_retry_is_not_a_completion(self):
        keys = ["1/0","1/1"]
        with TemporaryDirectory() as root,pair(root,"a","x",keys,True) as stores:
            db = stores[0]
            db.accept(db.scope,"1/1",1,expected(1))
            with self.assertRaisesRegex(ValueError,"unconfirmed"):
                db.deliver("1/1",1,expected(1),None)
            for store in stores:
                store.seal()
            r = reconcile(stores,"a","x",keys)
            self.assertEqual(r["pending"],keys)
            self.assertEqual(r["unconfirmed"],["1/1"])
