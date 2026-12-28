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


class ArchiveTest(unittest.TestCase):
    def setUp(self):
        from hashlib import sha256
        raw = Path(__file__).with_name("examples").joinpath("fork-51300143809.json").read_bytes()
        self.assertEqual(sha256(raw).hexdigest(),
                         "2ef6b5ba9e0c5d4f4d547e0de526683cbf2fba917d68114f6a15c8aca89b6dc0")
        self.data = json.loads(raw)

    def audit(self,report):
        from fork_review import audit
        return audit(report,"a43364312cb30f98f633d51664ac8fc8de04fc19","51300143809")

    def test_proof(self):
        result = self.audit(self.data)
        self.assertEqual(result,dict(crashes=12,attempts=7,published=3,deliveries=14,unique=11,
                         units=3,bytes_retained=408288,release=False,replayed=8,denied=7,
                         probe_conflicts=1))

    def test_catchup_checks_retry_body_before_projection(self):
        from copy import deepcopy
        fork = self.data["fork"]
        book = fork["book"]
        rows = fork["records"][:fork["held"][2][0]]
        start = fork["seed"][0]
        altered = deepcopy(rows)
        retry = altered[fork["lost"][0]]
        self.assertEqual(retry[3],"duplicate")
        retry[2]["compute"] += 1
        with self.assertRaises(Fenced):
            snapshot(altered,self.data["run"])
        with TemporaryDirectory() as root:
            cache = Path(root)/"replica"
            create(cache,book)
            def recover(history):
                def exchange(anchor,**kwargs):
                    return dict(tail=history[anchor[0]:],head=head(history))
                return sync(cache,book,fork["writers"][1],fork["epochs"][1],exchange)
            seed = recover(rows[:start])
            with self.assertRaises(Fenced):
                recover(altered)
            self.assertEqual(inspect(cache,book),seed)
            self.assertEqual(snapshot(recover(rows),self.data["run"]),self.data["receiver"])

    def test_false_claims(self):
        from copy import deepcopy
        for keys,value in [
                (("nodes","spare","volume"),"meter-data"),(("seed",0),7),(("lost",0),8),
                (("epochs",1),1),(("late",0,0),200),(("offline",1,0),200),
                (("inflight","message","compute"),1),(("resume","point"),"timeout"),
                (("held",2,0),15),(("caught",0,1,"visits"),[]),(("final",0,0),17),
                (("records",14,0),1),(("records",16,2,"compute"),1),
                (("online",2,0),200),(("online",4,1,"events"),[])]:
            with self.subTest(keys=keys):
                altered = deepcopy(self.data)
                dst = altered["fork"]
                for k in keys[:-1]:
                    dst = dst[k]
                dst[keys[-1]] = value
                with self.assertRaises(ValueError):
                    self.audit(altered)

    def test_shadow_cannot_replace_check_at_commit(self):
        from fork_questions import study
        result = study(self.data["receiver"]["events"][0])
        self.assertEqual(result["ambiguous"],4)
        self.assertEqual(result["baseline"],["valid_order","writer","epoch","prefix"])
        self.assertEqual(result["candidate"],["valid_order","late_writer","late_epoch","late_prefix"])
        self.assertEqual((result["held"],result["accepted"]),(10,2))
        self.assertEqual(result["before"],dict(false_accept=8,false_reject=1))
        self.assertEqual(result["after"],dict(false_accept=0,false_reject=0))
        self.assertEqual(result["boundary"],dict(false_accept=1,false_reject=0))
        self.assertTrue(result["unresolved"])
        self.assertFalse(result["release"])
