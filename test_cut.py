from copy import deepcopy
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from closed_book import digest,lookup,rebuild,store
from cut_review import audit,issue
from cut_trial import capture,recover
from fork_journal import acknowledge,commit
from meter_service import canonical
from meter_volume import Fenced


class ClosedOrder(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name)
        order = json.loads(Path("examples/recovery-51436333113-A-warm.json").read_bytes())
        self.scope = order["commit"],"51436333113-1"
        self.packet = capture(order,root)
        self.doc = issue(self.packet,*self.scope,"1"*64)
        self.path = root/"cut.json"
        self.path.write_text(canonical(self.doc))
        self.pin = digest(self.doc)
        self.args = self.path,self.pin,*self.scope
        self.query = self.doc["history"][4][2]

    def test_end_to_end(self):
        result = recover(self.root,self.pin,*self.scope,"2"*64)
        def review(host):
            return audit(self.packet,self.doc,result,*self.scope,host,self.pin)
        report = review("3"*64)
        self.assertEqual((report["effective"],report["stale_replay_total"],report["extra"]),(4,5,0))
        self.assertRaises(ValueError,review,"1"*64)
        result["answers"][0]["additional_units"] = 1
        self.assertRaises(ValueError,review,"3"*64)

    def test_journal_and_order_must_agree(self):
        for field,value in (("owner","999999"),("units",1),("reverses",""),("storage",2)):
            packet = deepcopy(self.packet)
            rows = packet["accepted"]["history"]
            rows[5][2][field] = value
            packet["accepted"]["head"] = [len(rows),digest(rows)]
            self.assertRaises(ValueError,issue,packet,*self.scope,"1"*64)
        self.packet["order"]["order"]["meter"][5]["line"]["units"] = 1
        self.assertRaises(ValueError,issue,self.packet,*self.scope,"1"*64)

    def test_refuse_before_creation(self):
        target = self.root/"copy"
        self.path.write_text(canonical(dict(self.doc,status="open")))
        self.assertRaises(Fenced,rebuild,target,*self.args)
        self.path.unlink()
        self.assertRaises(Fenced,rebuild,target,*self.args)
        self.assertFalse(target.exists())

    def test_cannot_reuse_or_write_copy(self):
        target = self.root/"copy"
        fresh = rebuild(target,*self.args)
        self.assertRaises(FileExistsError,rebuild,target,*self.args)
        for ref in (fresh,store(self.root/"stale")):
            args = self.doc["book"],self.doc["writer"],1,self.doc["head"]
            self.assertRaises(Fenced,commit,ref.journal,*args,self.query)
            self.assertRaises(Fenced,acknowledge,ref,*args)

    def test_same_length_different_content(self):
        ref = rebuild(self.root/"copy",*self.args)
        line = deepcopy(self.doc["history"][4])
        line[2]["storage"] += 1
        with sqlite3.connect(ref.journal) as db:
            db.execute("UPDATE records SET line=? WHERE seq=5",(canonical(line),))
        self.assertRaises(Fenced,lookup,ref,*self.args,self.query)


class ArchivedOrder(unittest.TestCase):
    def test_approved_for_receipt_lookup_only(self):
        from cut_evidence import replay
        report = replay()
        self.assertEqual((report["effective"],report["extra"],report["denials"]),(4,0,11))
        self.assertFalse(report["release"])
