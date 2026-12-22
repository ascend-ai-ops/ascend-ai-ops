import copy
from pathlib import Path
import tempfile
import unittest
from dispute import initialize,submit,snapshot
from dispute_trial import run
from dispute_review import audit


class DisputeTest(unittest.TestCase):
    def test_scope(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"state"
            scope=initialize(path)
            for i in range(len(scope)):
                wrong=list(scope)
                wrong[i]="foreign"
                self.assertEqual(submit(path,wrong,"reviewer","approve",1),"invalid")
            for version in (True,-1,0,2**64):
                self.assertEqual(submit(path,scope,"reviewer","approve",version),"invalid")
            self.assertEqual(snapshot(path)["events"],[])

    def test_concurrent(self):
        data=run()
        result=audit(data)
        self.assertEqual(result["revoked"]["net"],30)
        self.assertEqual(result["applied"]["net"],29)
        for case in ("duplicate","original","role","late","crash","ticket","missing"):
            with self.subTest(case=case),self.assertRaises(ValueError):
                changed=copy.deepcopy(data)
                row=changed["applied"]["final"]
                if case=="duplicate":
                    row["adjustments"]*=2
                if case=="original":
                    row["original"][9][2]=0
                if case=="role":
                    row["events"][7][1]="reviewer"
                if case=="late":
                    changed["revoked"]["final"]["adjustments"]=row["adjustments"]
                if case=="crash":
                    changed["race"]["after_crash"]["adjustments"]=row["adjustments"]
                if case=="ticket":
                    row["batch"][0][3]="other"
                if case=="missing":
                    row["events"].pop()
                audit(changed)
