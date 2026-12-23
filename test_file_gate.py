from contextlib import closing
from dataclasses import replace
from hashlib import sha256
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from file_gate import Catalog, Grant, SCOPE
from file_trial import exercise
from observability.paths import decode
from path_replay import ARCHIVE
from pathlib import Path
import json


class Publications(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.c = c = Catalog(root.name)
        self.addCleanup(c.close)
        c.init()
        _,self.items = decode(json.loads(Path(__file__).with_name("examples").joinpath(
            ARCHIVE).read_bytes())["events"][1]["rows"])
        c.pool.publish(1,self.items)
        self.g = g = Grant("trainer",c.ledger.issue("trainer",60_000_000_000),
                           c.pool.reserve(*SCOPE,1,1),1,1)
        self.name = c.stage(g,1,b"abc")

    def sync(self):
        self.c.materialize(self.g,self.name,b"abc",lambda phase: None)

    def test_no_bypass(self):
        c,g = self.c,self.g
        with self.assertRaises(sqlite3.IntegrityError):
            c.ledger.commit(g.lease,g.owner,1,b"abc")
        with self.assertRaises(sqlite3.IntegrityError):
            c.pool.confirm_drain(SCOPE[1],g.hold)
        with self.assertRaises(PermissionError):
            c.publish(g,self.name)
        self.sync()
        for wrong in (dict(owner="other"),dict(hold="wrong"),dict(lease="wrong"),
                      dict(epoch=True),dict(version=0)):
            with self.subTest(wrong=wrong),self.assertRaises(PermissionError):
                c.publish(replace(g,**wrong),self.name)
        self.assertIsNone(c.latest())

    def test_retention_and_damage(self):
        c,g = self.c,self.g
        self.sync()
        self.assertEqual(c.read(g),(0,None))
        self.assertEqual(c.publish(g,self.name),"published")
        self.assertEqual(c.publish(g,self.name),"duplicate")
        self.assertEqual(c.read(g),(1,b"abc"))
        self.assertEqual(c.pool.used(),(300,800,4,25))
        (c.files/self.name).write_bytes(b"xyz")
        with self.assertRaises(ValueError):
            c.read(g)
        with self.assertRaises(ValueError):
            c.reconcile(self.name)
        c.pool.confirm_drain(SCOPE[1],g.hold)
        self.assertEqual(c.pool.used(),(0,1,1,0))
        c.pool.register("full","red",3)
        with self.assertRaises(BufferError):
            c.pool.reserve("red","full",1,1)

    def test_rebuild(self):
        self.sync()
        c = self.c
        c.pool.publish(2,None)
        with self.assertRaises(PermissionError):
            c.publish(self.g,self.name)
        with self.assertRaises(PermissionError):
            c.read(self.g)
        self.assertEqual(c.reconcile(self.name),"removed")
        self.assertEqual(list(c.files.iterdir()),[])

    def test_lease_expiry(self):
        self.sync()
        self.c.ledger.clock = lambda: 10**20
        with self.assertRaises(PermissionError):
            self.c.publish(self.g,self.name)
        self.assertIsNone(self.c.latest())

    def test_actual_exits(self):
        with TemporaryDirectory() as directory:
            def produce(index,grant):
                with closing(Catalog(directory)) as observer:
                    step,previous = observer.read(grant)
                return step+1,bytes([step+1]),sha256(previous).hexdigest() if previous else None
            result = exercise(directory,"lab","test",["1","2"],produce)
            self.assertEqual([r["exit"] for r in result["rows"]],[0,0,0,0,-9,-9,0])
            self.assertEqual([len(r["visible"]) for r in result["rows"]],[1,1,1,1,1,2,3])
            self.assertEqual(result["settled"],"matched")
            self.assertEqual([r["retained"][2] for r in result["rows"]],[1,1,1,1,1,2,3])
