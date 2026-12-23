from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic_ns,sleep
import unittest

from delivery_pressure import ARMS,Pressure,THRESHOLD,pressure_schedule,select
from engine_path import expected
from handoff_store import Ledger
from pressure_review import verify_pressure


class PressureTest(unittest.TestCase):
    def test_schedule_and_threshold(self):
        work = list(pressure_schedule(91))
        self.assertEqual(len(work),144)
        for i in range(0,144,3):
            rows = work[i:i+3]
            self.assertEqual({r["mode"] for r in rows},set(ARMS))
            self.assertEqual(len({tuple(sorted(dict(r,mode=None).items())) for r in rows}),1)
        self.assertFalse(select("adaptive",16,THRESHOLD-1))
        self.assertTrue(select("adaptive",16,THRESHOLD))
        self.assertFalse(select("adaptive",15,100*THRESHOLD))

    def test_receipts_and_route_proof(self):
        for site in ("transport","flush","writer","quiet"):
            with self.subTest(site=site),TemporaryDirectory() as base:
                a = Ledger(Path(base)/"normal","trial",["1/15"],"writer")
                b = Ledger(Path(base)/"priority","trial",["1/16"],"writer")
                with ThreadPoolExecutor(1) as writer,ThreadPoolExecutor(1) as urgent:
                    router = Pressure("adaptive",writer,urgent,a,b)
                    events = [{"index":i} for i in range(17)]
                    for i in (15,16):
                        event = events[i]
                        event.update(returned=monotonic_ns(),answer=[expected(i)])
                        router.submit(event,("1/"+str(i),i,expected(i),None),site if i==15 else "quiet",30)
                        if i==15:
                            sleep(.009)
                    router.drain()
                self.assertEqual([a.seal()[0][0],b.seal()[0][0]],["1/15","1/16"])
                a.close()
                b.close()
                case = dict(at=15,ms=30,site=site,mode="adaptive")
                row = dict(events=events,finish=monotonic_ns())
                self.assertEqual(verify_pressure(case,row)["probes"],1)
                events[16]["age"] += 1
                with self.assertRaisesRegex(ValueError,"queue snapshot"):
                    verify_pressure(case,row)
