from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from tempfile import TemporaryDirectory
from time import monotonic_ns as clock
from unittest import TestCase

from engine_path import expected
from handoff_pair import pair,reconcile
from proof_pipeline import ARMS,MS,Pipeline,schedule
from proof_review import audit


class ProofQueue(TestCase):
    def test_layouts(self):
        tasks = list(schedule(1131))
        self.assertEqual(len(tasks),144)
        self.assertEqual({task["at"] for task in tasks},{13,14,15})
        for i in range(0,144,8):
            jobs = tasks[i:i+8]
            self.assertEqual([j["mode"] for j in jobs[:4]],[j["mode"] for j in jobs[7:3:-1]])
            self.assertEqual(set(j["mode"] for j in jobs),set(ARMS))
            for j in jobs:
                self.assertEqual(j["arrivals"],sorted(jobs[0]["arrivals"]))
                self.assertEqual(j["priority"],jobs[0]["priority"])
                self.assertEqual(j["train"],jobs[0]["train"])

    def execute(self,mode,expired=False):
        case = dict(mode=mode,proof_ms=40,proof_at=0,at=6,ms=0,priority=[0,7],arrivals=[0]*8)
        keys = ["1/"+str(i) for i in range(8)]
        with TemporaryDirectory() as path:
            with pair(path,"order",mode,keys,create=True) as stores:
                with ThreadPoolExecutor(1) as writer,ThreadPoolExecutor(1) as proofs:
                    q = Pipeline(mode,writer,proofs,*stores)
                    row = dict(begin=clock(),events=[])
                    for i,key in enumerate(keys):
                        limit = row["begin"] if expired and i==6 else None
                        now = clock()
                        e = dict(index=i,answer=[expected(i)],dispatch=now,rpc=now,submitted=clock(),
                                 checked=clock(),returned=clock(),collected=clock(),limit=limit)
                        q.submit(e,(key,i,expected(i),limit),"flush" if i>=6 else "quiet",0,40 if i==0 else 0)
                        row["events"].append(e)
                    q.drain()
                    row["finish"] = clock()
                for db in stores:
                    db.seal()
            with pair(path,"order",mode,keys) as stores:
                state = reconcile(stores,"order",mode,keys)
                self.assertEqual(state["unconfirmed"],[])
                self.assertEqual(state["pending"],["1/6"] if expired else [])
        return case,row

    def test_real_transactions(self):
        for mode in ARMS:
            with self.subTest(mode=mode):
                case,row = self.execute(mode,True)
                summary = audit(case,row)
                self.assertEqual(summary["proofs"],7)
                self.assertEqual(summary["saved_files"],int(mode=="pruned"))
                if mode in ("capped","pruned"):
                    self.assertLessEqual(summary["peak_sum"],4)

    def test_no_false_completion(self):
        case,row = self.execute("pruned",True)
        for i,name,val in [(6,"accounted",clock()),(0,"proof_ready",0),(6,"pruned",False),
                           (1,"witness_id",-1),(3,"admitted",0)]:
            copy = deepcopy(row)
            copy["events"][i][name] = val
            with self.assertRaises(ValueError):
                audit(case,copy)
