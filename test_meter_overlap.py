from pathlib import Path
import os
from tempfile import TemporaryDirectory
from time import monotonic_ns
from unittest import TestCase
from unittest.mock import patch

from alarm_journal import create,Dispatch,PAIR,read
from meter_overlap import Meter,model_sample


class ConcurrentMeterTest(TestCase):
    def test_recovered_alarm_does_not_repeat_either_bill(self):
        for layout in ("shared","separate","sliced"):
            with self.subTest(layout=layout), TemporaryDirectory() as root, patch.dict(
                    os.environ,METER_LAYOUT=layout):
                path = Path(root)/"alarms.db"
                scope = ["blue","train-1","test-"+layout]
                create(path,scope)
                lab = Meter(layout,path,scope)
                rpc = Dispatch(str(path),scope)
                try:
                    key = "other_free","fresh",monotonic_ns()
                    self.assertEqual(rpc.ask(key,"reserve")["outcome"],"reserved")
                    self.assertEqual(rpc.ask(key,"claim")["outcome"],"claimed")
                    before,after = model_sample(),model_sample()
                    result_at = monotonic_ns()
                    lab.overlap(key[1],before,after)
                    receipt = rpc.complete(key,result_at,PAIR)
                    self.assertEqual(receipt,dict(ids=PAIR,end=result_at))
                    lab.replied()
                    data = lab.collect()
                    if layout=="sliced":
                        self.assertEqual([r["visible"] for r in data["writer"]["chunks"]],[0]*7+[32])
                        self.assertTrue(data["writer"]["resumed"])
                    with self.assertRaises(RuntimeError):
                        lab.overlap(key[1],before,after)
                finally:
                    rpc.stop()
                self.assertEqual([x[1] for x in rpc.exits],[75,0])
                self.assertEqual(len(data["rows"]),32)
                self.assertEqual(sum(v[-1] for v in data["rows"]),528)
                self.assertEqual(data["writer"]["replay"],0)
                (_,pid,attempt,busy,locked), = data["finish"]
                self.assertEqual(pid,rpc.exits[0][0])
                self.assertLess(attempt,data["writer"]["ending"])
                self.assertEqual(busy is not None,layout!="separate")
                self.assertEqual(locked>data["writer"]["ending"],layout=="shared")
                self.assertEqual(len(read(path)["entries"]),1)
