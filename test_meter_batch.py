from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase

from alarm_journal import connect
from meter_batch import expected,install,stage,visible


class BillingBatchTest(TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.path = Path(root.name)/"meter.db"
        self.path.touch()
        install(self.path,"trial")

    def test_crash_before_publication_then_two_recoveries(self):
        for i in range(7):
            stage(self.path,"trial",i)
            self.assertEqual(visible(self.path),[])
        child = """import sys,os
from meter_batch import stage
class Interrupted:
    def set(self):
        os._exit(43)
stage(sys.argv[1],"trial",7,opened=Interrupted())
"""
        result = subprocess.run([sys.executable,"-B","-c",child,str(self.path)],timeout=10,
                                cwd=Path(__file__).parent)
        self.assertEqual(result.returncode,43)
        self.assertEqual(visible(self.path),[])
        with closing(connect(self.path)) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM staging").fetchone(),(28,))
        with ThreadPoolExecutor(2) as pool:
            calls = [pool.submit(stage,self.path,"trial",7) for _ in range(2)]
        self.assertEqual(sum(x.result() is not None for x in calls),1)
        self.assertEqual(visible(self.path),expected("trial"))
        for i in range(8):
            self.assertIsNone(stage(self.path,"trial",i))

    def test_corruption_missing_prefix_or_renamed_batch_stops_publication(self):
        for run,index in (("other",0),("trial",1),("trial",8),("trial",True)):
            with self.assertRaises(ValueError):
                stage(self.path,run,index)
        stage(self.path,"trial",0)
        with closing(connect(self.path)) as db,db:
            db.execute("UPDATE staging SET units=99 WHERE seq=1")
        with self.assertRaises(ValueError):
            stage(self.path,"trial",1)
        self.assertEqual(visible(self.path),[])
