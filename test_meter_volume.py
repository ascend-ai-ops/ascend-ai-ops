from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from meter_node import send
from meter_service import accept, snapshot
from meter_volume import Fenced, claim, provision


class VolumeTest(unittest.TestCase):
    def setUp(self):
        home = TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.root = Path(home.name)
        self.db = self.root/"book.db"
        self.id = "a"*32
        data = json.loads(Path(__file__).with_name("examples").joinpath(
            "restart-51294078014.json").read_bytes())
        self.msg = data["receiver"]["events"][0]
        self.run = self.msg["run"]

    def test_missing_empty_and_wrong(self):
        with self.assertRaises(sqlite3.OperationalError):
            claim(self.db,self.id,0,None)
        self.assertFalse(self.db.exists())
        provision(self.db,self.id)
        with self.assertRaises(FileExistsError):
            provision(self.db,self.id)
        with self.assertRaises(Fenced):
            claim(self.db,"b"*32,0,None)
        with self.assertRaises(Fenced):
            accept(self.db,self.msg)
        a = claim(self.db,self.id,0,None)
        accept(a,self.msg)
        with self.assertRaises(Fenced):
            claim(self.db,self.id,1,None)
        self.assertEqual(len(snapshot(a,self.run)["events"]),1)

    def test_rollback_and_equal_length_change(self):
        provision(self.db,self.id)
        a = claim(self.db,self.id,0,None)
        accept(a,self.msg)
        head = a.ready()["head"]
        with sqlite3.connect(self.db) as db:
            db.execute("UPDATE deliveries SET disposition='duplicate'")
        with self.assertRaises(Fenced):
            claim(self.db,self.id,1,head)
        with sqlite3.connect(self.db) as db:
            db.execute("DELETE FROM deliveries")
        with self.assertRaises(Fenced):
            claim(self.db,self.id,1,head)

    def test_race(self):
        provision(self.db,self.id)
        a = claim(self.db,self.id,0,None)
        book = a.ready()["head"]
        def promote(_):
            try:
                return claim(self.db,self.id,1,book)
            except Fenced:
                return None
        with ThreadPoolExecutor(2) as pool:
            b, = filter(None,pool.map(promote,range(2)))
        self.assertEqual(accept(b,self.msg)["result"],"inserted")
        with self.assertRaises(Fenced):
            accept(a,self.msg)
        with self.assertRaises(Fenced):
            snapshot(a,self.run)

    def launch(self,n,mode,anchor):
        child = subprocess.Popen([sys.executable,"-B",str(Path(__file__).with_name("meter_node.py")),"serve"],
                                 stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
        def done():
            if child.poll() is None:
                child.kill()
            child.wait(timeout=5)
            child.stdout.close()
        self.addCleanup(done)
        config = dict(path=str(self.db),volume=self.id,previous=n-1,anchor=anchor,
                      mode=mode,run=self.run,host="127.0.0.1",port=0)
        child.stdin.write(json.dumps(config))
        child.stdin.close()
        started = json.loads(child.stdout.readline())
        return child,"127.0.0.1:"+str(started["port"]),started

    def test_crash_during_conflict(self):
        first,addr,_ = self.launch(1,"before",None)
        self.assertEqual(send(addr,"/receive",self.msg)[0],200)
        anchor = send(addr,"/ready")[1]["head"]
        conflict = dict(self.msg,compute=88)
        def interrupt(child,host,label):
            with ThreadPoolExecutor(1) as pool:
                result = pool.submit(send,host,"/receive",conflict)
                self.assertEqual(json.loads(child.stdout.readline())["point"],label)
                child.kill()
                self.assertEqual(child.wait(timeout=5),-9)
                self.assertEqual(result.result(),[0,None])
        interrupt(first,addr,"conflict-in-tx")
        _,obsolete,start = self.launch(2,"normal",anchor)
        self.assertEqual(start["main"]["visits"],[[self.msg["event"],"inserted"]])
        next_worker,next_addr,_ = self.launch(3,"after",anchor)
        self.assertEqual(send(obsolete,"/receive",conflict)[0],503)
        interrupt(next_worker,next_addr,"conflict-committed")
        _,new,start = self.launch(4,"normal",anchor)
        self.assertEqual(start["main"]["visits"][-1],[self.msg["event"],"conflict"])
        self.assertEqual(send(new,"/snapshot/"+self.run)[1]["events"],[self.msg])
