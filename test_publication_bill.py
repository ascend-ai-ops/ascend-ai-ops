from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import unittest

from file_review import audit
from lease_bill import match_epochs
from publication_bill import reconcile


FIRST = "51290141887"
BASE = "b42bdad56a7a603ed2b16725694804a82de34441"


def read(run,digest):
    payload = Path(__file__).with_name("examples").joinpath(f"file-report-{run}.json").read_bytes()
    if sha256(payload).hexdigest()!=digest:
        raise ValueError("archive changed")
    return json.loads(payload)


def first():
    return read(FIRST,"c59ffd14569e2f09ad67ff5e4bbb271d1f90db66714917758df70d3617f6c613")


class FileBill(unittest.TestCase):
    def setUp(self):
        self.data = d = first()
        self.summary = audit(d,BASE,FIRST)
        # Reconstruct the generation for v1. It was not on the original line.
        self.attempts = [[r["name"],r["owner"],r["epoch"],r["epoch"],r["step"],r["digest"],
                          "live" if r["action"]=="kept" else "aborted"] for r in d["rows"]]
        self.lines = []
        for line in d["meter"]:
            record = self.attempts[int(line["event"].split("-")[1])]
            self.lines.append(dict(epoch=record[2],storage=record[3],name=record[0],line=line))

    def generic(self,meter):
        return match_epochs(self.data["steps"],self.data["leases"],FIRST,meter)

    def strict(self,meter):
        d = self.data
        return reconcile(FIRST,d["steps"],d["leases"],self.attempts,meter)

    def test_ambiguous_retries(self):
        self.assertEqual((self.summary["published"],self.summary["distinct_digests"]),(3,3))
        self.assertEqual(self.generic(self.lines),"matched")
        wrong = deepcopy(self.lines)
        self.assertEqual(wrong[9]["epoch"],11)
        wrong[9]["epoch"]=3
        self.assertEqual(self.generic(wrong),"pending")
        self.assertEqual(self.generic(self.lines+[wrong[9]]),"conflict")
        self.assertEqual(self.strict(wrong),"conflict")
        self.assertEqual(self.strict(self.lines[::-1]*2),"matched")

    def test_each_generation_and_credit(self):
        for i,line in enumerate(self.lines):
            for owner,epoch,_ in self.data["leases"]:
                if line["line"]["owner"]==owner and line["epoch"]!=epoch:
                    changed = deepcopy(self.lines)
                    changed[i]["epoch"]=epoch
                    with self.subTest(index=i,epoch=epoch):
                        self.assertNotEqual(self.generic(changed),"matched")
                        self.assertEqual(self.strict(changed),"conflict")
        for key in ("epoch","storage","name"):
            changed = deepcopy(self.lines)
            for i in (1,2):
                changed[i][key] = self.lines[5][key]
            self.assertEqual(self.strict(changed),"conflict")
        self.assertEqual(self.strict(self.lines[:1]+self.lines[3:]),"pending")

    def test_corrupt_evidence(self):
        for fault in ("premature","exposure","oldfile","lag","credit","adam","receipt","origin"):
            d = first()
            r = d["rows"][4]
            if fault=="premature":
                r["early_drain"]="released"
            if fault=="exposure":
                r["events"][-1][1]=d["rows"][5]["visible"]
            if fault=="oldfile":
                d["rows"][5]["visible"][1][3]=r["name"]
            if fault=="lag":
                r["retained"][2]+=1
            if fault=="credit":
                d["meter"].pop(2)
            if fault=="adam":
                d["proofs"][1]["next_state"]["adam"]=False
            if fault=="receipt":
                d["rows"][5]["exit"]=0
            if fault=="origin":
                d["schema"]=2
            with self.subTest(fault=fault),self.assertRaises(ValueError):
                audit(d,BASE,FIRST)
