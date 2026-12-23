import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic_ns as clock

from burst_link import Sender,transfer
from burst_review import check_link
from evening import trace


def reply(tag):
    ids = [r[0] for r in trace(7) if r[1:3]==("alarm",9)]
    t = clock()
    return [tag,"100",t,1,t,t,"executed",[t+1,ids,False],clock()+1]


class Bursts(unittest.TestCase):
    def test_ack(self):
        for mode,expected in (("small",4096),("feedback",16384),("capped",8192),("separate",16384)):
            tx = Sender(mode)
            self.assertEqual(tx.length(0,65536),4096)
            tx.ack(4096,10_000_000)
            self.assertEqual(tx.length(4096,65536),4096)
            tx.ack(4096,25_000_000)
            self.assertEqual(tx.length(16384,65536),expected)
            self.assertEqual(tx.length(12288,65536),4096)
            tx.ack(expected,250_000_000)
            self.assertEqual(tx.length(32768,65536),4096)

    def test_alarm_only(self):
        for policy in ("feedback","separate"):
            with TemporaryDirectory() as folder:
                file = Path(folder)/"empty"
                scenario = [32768,24_000_000,360_000_000]
                row = transfer(b"",file,"test-0",policy,reply,scenario)
                self.assertFalse(file.exists())
                event = dict(link=row,scenario=scenario)
                self.assertEqual(len(check_link(event,policy,0,"100",0,clock()+1,"test")),1)
                row["alarms"][0][0]+=1
                with self.assertRaises(ValueError):
                    check_link(event,policy,0,"100",0,clock()+1,"test")
