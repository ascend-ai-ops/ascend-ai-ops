from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest

from observability.paths import decode
from path_replay import recorded, ARCHIVE
from storage_grants import Pool, TTL, KINDS


class SharedPool(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        list(recorded())  # Verify the original archive digest and monitoring contract.
        data = json.loads(Path(__file__).with_name("examples").joinpath(ARCHIVE).read_bytes())
        cls.frames = [decode(e["rows"])[1] for e in data["events"]]

    def setUp(self):
        home = TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.path = Path(home.name)/"pool.sqlite"
        self.now = 100
        self.desk = Pool(self.path, lambda: self.now)
        self.addCleanup(self.desk.db.close)
        self.desk.init()
        self.desk.publish(1,self.frames[1])
        self.desk.register("trainer","blue",2)
        self.desk.register("replica","red",1,2)
        self.blue = ("blue","trainer",1,1)
        self.red = ("red","replica",1,1)

    def test_race(self):
        gate = Barrier(2)
        def attempt(args):
            peer = Pool(self.path, lambda: self.now)
            try:
                gate.wait(timeout=5)
                return peer.reserve(*args)
            except BufferError:
                return None
            finally:
                peer.db.close()
        with ThreadPoolExecutor(2) as group:
            result = list(group.map(attempt, (self.blue,self.red)))
        self.assertEqual(sum(bool(x) for x in result), 1)
        self.assertEqual(self.desk.used(),(600,1600,8,50))
        winner = 0 if result[0] else 1
        claim, other = ((self.blue,self.red),(self.red,self.blue))[winner]
        token = result[winner]
        desk = self.desk
        self.assertEqual(token,desk.reserve(*claim))
        self.assertTrue(desk.commit(*claim,token,1,b"x"))
        self.assertFalse(desk.commit(*claim,token,1,b"x"))
        desk.change(claim[1],1,False)
        with self.assertRaises(PermissionError):
            desk.commit(*claim,token,2,b"x")
        with self.assertRaises(BufferError):
            desk.reserve(*other)
        with self.assertRaises(PermissionError):
            desk.confirm_drain(other[1],token)
        desk.confirm_drain(claim[1],token)
        new = desk.reserve(*other)
        self.assertTrue(desk.commit(*other,new,1,b"y"))
        self.assertEqual(desk.db.execute("SELECT count(*) FROM commits").fetchone()[0],2)
        self.assertEqual(desk.used(),(600,1600,8,50))

    def test_independent_limits_and_no_partial_hold(self):
        desk = self.desk
        desk.register("single","blue",1)
        for version,name in enumerate(KINDS,2):
            items = dict(self.frames[1])
            r = items[name]
            items[name] = replace(r,free=2*r.reserve)
            desk.publish(version,items)
            with self.assertRaises(BufferError):
                desk.reserve("red","replica",1,version)
            self.assertEqual(desk.used(),(0,0,0,0))
        desk.reserve("blue","single",1,version)
        self.assertEqual(desk.used(),(300,800,4,25))

    def test_identity_replay_and_renewal(self):
        desk = self.desk
        token = desk.reserve(*self.blue)
        desk.register("other","blue",1)
        for args in (("red","trainer",1,1),("blue","trainer",True,1),
                     ("blue","other",1,1),self.red):
            with self.assertRaises(PermissionError):
                desk.commit(*args,token,1,b"bad")
        desk.commit(*self.blue,token,1,b"ok")
        for seq,payload in ((1,b"changed"),(3,b"gap")):
            with self.assertRaises(ValueError):
                desk.commit(*self.blue,token,seq,payload)
        desk.change("trainer",1,False)
        desk.change("trainer",2,True)
        with self.assertRaises(PermissionError):
            desk.change("trainer",1,False)
        renewed = ("blue","trainer",3,1)
        with self.assertRaises(PermissionError):
            desk.reserve(*renewed)
        desk.confirm_drain("trainer",token)
        fresh = desk.reserve(*renewed)
        self.assertNotEqual(fresh,token)
        with self.assertRaises(PermissionError):
            desk.commit(*renewed,token,1,b"bad")
        with self.assertRaises(PermissionError):
            desk.confirm_drain("trainer",token)
        self.assertTrue(desk.commit(*renewed,fresh,1,b"ok"))

    def test_valid_until_and_stale_snapshot(self):
        desk = self.desk
        token = desk.reserve(*self.blue)
        self.now += TTL
        with self.assertRaises(PermissionError):
            desk.commit(*self.blue,token,1,b"bad")
        with self.assertRaises(PermissionError):
            desk.reserve(*self.blue)
        items = dict(self.frames[1])
        items["metadata"] = replace(items["metadata"],age_s=14)
        desk.publish(2,items)
        with self.assertRaises(BufferError):
            desk.reserve("red","replica",1,2)
        desk.confirm_drain("trainer",token)
        self.now += 1_000_000_000
        with self.assertRaises(PermissionError):
            desk.reserve("red","replica",1,2)

    def test_path_telemetry_sequence(self):
        desk = self.desk
        desk.publish(2,self.frames[2])  # Port loss alone does not stop storage.
        token = desk.reserve("blue","trainer",1,2)
        for version in range(3,9):
            desk.publish(version,self.frames[version])
            with self.assertRaises(PermissionError):
                desk.commit("blue","trainer",1,2,token,1,b"bad")
            if version == 3:
                desk.confirm_drain("trainer",token)
            with self.assertRaises(BufferError):
                desk.reserve("red","replica",1,version)
        with self.assertRaises(ValueError):
            desk.publish(1,self.frames[1])
        desk.publish(9,self.frames[9])
        self.assertTrue(desk.reserve("red","replica",1,9))

    def test_review_rejects_tampered_handoffs(self):
        from storage_trial import run
        from storage_review import check
        raw = json.dumps(run("lab"))
        self.assertEqual(check(json.loads(raw),"lab")["unique_commits"],64)
        for case in ("duplicate","early","omission","extra","counter","origin"):
            data = json.loads(raw)
            trace = data["rounds"][0]["trace"]
            if case == "duplicate":
                trace[0]["live"] *= 2
            if case == "early":
                trace[2]["live"] = []
            if case == "omission":
                trace.pop(1)
            if case == "extra":
                trace[1]["writes"].append(["trainer-0",2,"58"])
            if case == "counter":
                trace[-1]["writes"][0][1] += 1
            if case == "origin":
                data["archive"] = "changed"
            with self.subTest(case=case),self.assertRaises(ValueError):
                check(data,"lab")

    def test_github_receipts(self):
        from hashlib import sha256
        from storage_review import check
        raw = Path(__file__).with_name("examples").joinpath("storage-51288242085.json").read_bytes()
        self.assertEqual(sha256(raw).hexdigest(),"620546e7121a1ff01b10d3b5810adf2dcbe92ca0f312ac789dc78eff44eb2de7")
        result = check(json.loads(raw),"65f0ba6b8fbae5d8df9ba75605574432edcc4a6e")
        self.assertEqual(result["wins"],dict(trainer=14,replica=18))
        self.assertFalse(result["release"])
