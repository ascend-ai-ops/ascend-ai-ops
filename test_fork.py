from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
from pathlib import Path
import shutil
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from fork_journal import commit, create, head, inspect, promote, sync, snapshot
from meter_service import accept
from meter_volume import Fenced, claim, provision


class ReplicaTest(unittest.TestCase):
    def setUp(self):
        home = TemporaryDirectory()
        self.addCleanup(home.cleanup)
        root = Path(home.name)
        self.j,self.a,self.b = [root/name for name in "jab"]
        self.book,self.first,self.next = [x*32 for x in "fab"]
        self.msg = json.loads(Path(__file__).with_name("examples").joinpath(
            "volume-51295846134.json").read_bytes())["receiver"]["events"][0]
        create(self.j,self.book,primary=True)
        create(self.a,self.book)
        promote(self.j,self.book,self.first,0,head([]),head([]))
        self.write = partial(sync,self.a,self.book,self.first,1,partial(commit,self.j))

    def test_baseline_copied_identity_does_not_fence(self):
        db = self.j.with_suffix(".old")
        provision(db,self.book)
        old = claim(db,self.book,0,None)
        shutil.copyfile(db,self.b)
        new = claim(self.b,self.book,1,old.ready()["head"])
        self.assertEqual(accept(old,self.msg)["result"],"inserted")
        self.assertEqual(accept(new,dict(self.msg,compute=88))["result"],"inserted")

    def test_inflight_and_competing_promotions(self):
        rows = self.write(self.msg)
        shutil.copyfile(self.a,self.b)
        def compete(writer):
            try:
                promote(self.j,self.book,writer,1,head(rows),head(rows))
                return writer
            except Fenced:
                return None
        with ThreadPoolExecutor(2) as t:
            winners = list(filter(None,t.map(compete,[self.next,"c"*32])))
        self.assertEqual(len(winners),1)
        with self.assertRaises(Fenced):
            self.write(self.msg)
        with self.assertRaises(Fenced):
            commit(self.j,self.book,self.first,2,head(rows),self.msg)
        current = sync(self.b,self.book,winners[0],2,partial(commit,self.j),self.msg)
        self.assertEqual(current[-1][-1],"duplicate")
        self.assertEqual(inspect(self.a,self.book),rows)

    def test_commit_before_cache_and_disconnect(self):
        def abort(_):
            raise OSError("lost")
        with self.assertRaises(OSError):
            self.write(self.msg,after=abort)
        self.assertEqual(inspect(self.a,self.book),[])
        rows = self.write(self.msg)
        self.assertEqual([x[-1] for x in rows],["inserted","duplicate"])
        self.j.unlink()
        for m in (None,self.msg):
            with self.assertRaises(sqlite3.OperationalError):
                self.write(m)
        self.assertFalse(self.j.exists())

    def test_divergence_and_wrong_book(self):
        rows = self.write(self.msg)
        conflict = dict(self.msg,compute=88)
        all_rows = self.write(conflict)
        self.assertEqual(snapshot(all_rows,self.msg["run"])["events"],[self.msg])
        changed = all_rows[:-1]+[[1,self.first,dict(conflict,compute=89),"conflict"]]
        for observed,candidate in [(rows,rows),(all_rows,changed),(all_rows,changed+rows)]:
            with self.assertRaises(Fenced):
                promote(self.j,self.book,self.next,1,head(observed),head(candidate))
        for book,anchor in [(self.book,head(changed)),("f"*31,head(rows)),("d"*32,head(rows))]:
            with self.assertRaises(Fenced):
                commit(self.j,book,self.first,1,anchor,self.msg)
        self.assertEqual(inspect(self.j,self.book),all_rows)
