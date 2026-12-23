from contextlib import closing
from copy import deepcopy
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase

from fork_journal import acknowledge,backup,commit,head,inspect,open_existing,promote,provision
from journal_rewind import inputs,scenario
from meter_volume import Fenced
from rewind_review import review


class JournalRewind(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for folder in ("history","external","sender"):
            (self.root/folder).mkdir()
        self.book,(self.a,self.b),self.visits = inputs()

    def test_restore_and_negative_evidence(self):
        data = json.loads(json.dumps({phase:scenario(phase,self.root)
                                      for phase in ("record","rollback","restore")}))
        self.assertEqual(review(data)["net"],3)
        for i in range(2):
            altered = deepcopy(data)
            altered["rollback"]["cases"][i]["after"]["history"][0] += 1
            with self.assertRaises(ValueError):
                review(altered)
        data["restore"]["history"][-1][-1] = "inserted"
        with self.assertRaises(ValueError):
            review(data)

    def store(self):
        store = provision(self.root/"j",self.root/"x",self.root/"s",self.book)
        promote(store,self.book,self.a,0,head([]),head([]))
        return store

    def test_failed_proof_write_rolls_back_insert(self):
        store = self.store()
        with closing(open_existing(store.witness)) as db,db:
            db.execute("""CREATE TRIGGER stop BEFORE UPDATE ON confirmed
                          BEGIN SELECT raise(ABORT,'no confirmation'); END""")
        with self.assertRaises(sqlite3.IntegrityError):
            commit(store,self.book,self.a,1,head([]),self.visits[0][0])
        with closing(open_existing(store.journal)) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM records").fetchone(),(0,))
        store.sender.unlink()
        with self.assertRaises(Fenced):
            inspect(store,self.book)
        self.assertFalse(store.sender.exists())

    def test_generation_only_rollback_and_missing_file(self):
        store = self.store()
        backup(store.journal,self.root/"snapshot")
        promote(store,self.book,self.b,1,head([]),head([]))
        backup(self.root/"snapshot",store.journal)
        with self.assertRaises(Fenced):
            commit(store,self.book,self.a,1,head([]))
        store.witness.unlink()
        with self.assertRaises(Fenced):
            promote(store,self.book,self.b,1,head([]),head([]))
        self.assertFalse(store.witness.exists())

    def test_sender_cannot_reduce_its_confirmed_prefix(self):
        store = self.store()
        receipt = commit(store,self.book,self.a,1,head([]),self.visits[0][0])
        acknowledge(store,self.book,self.a,1,receipt["head"])
        with self.assertRaises(Fenced):
            acknowledge(store,self.book,self.a,1,head([]))

    def test_joint_rollback_remains_undetectable_without_an_external_copy(self):
        store = self.store()
        files = (store.journal,store.witness,store.sender)
        for f in files:
            backup(f,f.with_suffix(".old"))
        first = commit(store,self.book,self.a,1,head([]),self.visits[0][0])
        acknowledge(store,self.book,self.a,1,first["head"])
        for f in files:
            backup(f.with_suffix(".old"),f)
        replay = commit(store,self.book,self.a,1,head([]),self.visits[0][0])
        self.assertEqual(replay["tail"][0][-1],"inserted")
