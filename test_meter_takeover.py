from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from alarm_journal import create,Dispatch,PAIR,connect
from meter_batch import install,stage
from meter_overlap import Meter,model_sample,now
from meter_takeover import configure,transfer,identity,snapshot
from meter_volume import Fenced


class TakeoverTests(TestCase):
    def test_fifth_slice_crash_and_missing_ack(self):
        for mode in ("cold","warm"):
            with self.subTest(mode=mode), TemporaryDirectory() as root, patch.dict(
                    os.environ,METER_LAYOUT="sliced",METER_RECOVERY=mode):
                path = Path(root)/"alarms.db"
                scope = ["blue","train-1","test-"+mode+"-sliced"]
                create(path,scope)
                meter = Meter("sliced",path,scope)
                rpc = Dispatch(str(path),scope)
                try:
                    key = "other_free","test",now()
                    self.assertEqual(rpc.ask(key,"reserve")["outcome"],"reserved")
                    self.assertEqual(rpc.ask(key,"claim")["outcome"],"claimed")
                    before,after = model_sample(),model_sample()
                    at = now()
                    meter.overlap(key[1],before,after)
                    self.assertEqual(rpc.complete(key,at,PAIR)["ids"],PAIR)
                    meter.replied()
                    data = meter.collect()
                finally:
                    rpc.stop()
                h = data["writer"]["handoff"]
                self.assertEqual((h["first"]["exit"],h["second"]["exit"]),(41,42))
                self.assertEqual([h["anchor"]["rows"],h["anchor"]["billed"]],[16,0])
                self.assertEqual([r[1] for r in h["history"]],[1]*4+[2]*4)
                self.assertEqual(h["second"]["ready"]<h["first"]["observed"],mode=="warm")
                self.assertEqual(snapshot(path)["rows"],data["rows"])
                self.assertEqual(sum(t[-1] for t in data["rows"]),528)

    def test_wrong_file_changed_anchor_and_two_claimants(self):
        with TemporaryDirectory() as root:
            path = Path(root)/"book"
            path.touch()
            install(path,"trial")
            owner = configure(path)
            with self.assertRaises(Fenced):
                stage(path,"trial",0)
            for n in range(4):
                stage(path,"trial",n,binding=owner)
            with closing(connect(path)) as db:
                prior = db.execute("SELECT * FROM stage_history ORDER BY idx").fetchall()
            for file_id,anchor in (([1,2],prior),(identity(path),prior[:-1]),
                                   (identity(path),list(reversed(prior)))):
                with self.assertRaises(Fenced):
                    transfer(owner,"trial",anchor,file_id)
            def claim():
                try:
                    return transfer(owner,"trial",prior,identity(path))[0]
                except Fenced:
                    return None
            with ThreadPoolExecutor(2) as pool:
                attempts = [pool.submit(claim) for _ in range(2)]
            winner, = [a.result() for a in attempts if a.result()]
            with self.assertRaises(Fenced):
                stage(path,"trial",4,binding=owner)
            self.assertEqual(stage(path,"trial",4,binding=winner)["index"],4)
