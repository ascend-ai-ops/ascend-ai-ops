import unittest
from slot_queue import Queue
from slot_review import verify_queue
from slot_archive import development
from slot_methods import proposal
from slot_protocol import contract


class TestQueue(unittest.TestCase):
    def test_priority_and_work_conservation(self):
        sent = []
        ready = set()
        def send(i):
            sent.append(i)
            return i
        q = Queue(17,True,iter(range(100)).__next__,ready.__contains__,send,send)
        for i in range(17):
            q.admit(i,False)
        self.assertEqual(sent,list(range(4)))
        ready.add(0)
        q.pump()
        self.assertEqual(sent[-1],16)
        ready.update(range(17))
        q.pump()
        self.assertEqual(sent,[0,1,2,3,16]+list(range(4,16)))
        self.assertEqual([i for _,i in q.work],list(range(17)))

    def test_capacity_and_order(self):
        row = dict(admissions=list(range(17)),calls=[[30+2*i,0,30+2*i,31+2*i,64] for i in range(17)])
        with self.assertRaisesRegex(ValueError,"priority order"):
            verify_queue(row)
        calls = row["calls"]
        for i,call in enumerate([calls[0],calls[16]]+calls[1:16]):
            call[0] = 30+i
            call[2:4] = [60+2*i,61+2*i]
        with self.assertRaisesRegex(ValueError,"depth"):
            verify_queue(row)

    def test_retained_sample(self):
        seal,_,_,report = development()
        self.assertEqual(report["windows"],64)
        self.assertEqual(sum(v["priority"] for v in report["totals"].values()),188)
        with self.assertRaisesRegex(ValueError,"reused"):
            proposal(seal)
        plan = proposal(contract("test","unseen"))
        for group in plan["rules"].values():
            for rule in group.values():
                self.assertEqual(rule["searched"],16)
                self.assertGreater(rule["score"]["breaches"][0],0)

    def test_merge_only_existing_ordinary_backlog(self):
        merged = []
        ready = set()
        def combine(i,j):
            merged.append((i,j))
            return i,j
        q = Queue(17,True,iter(range(100)).__next__,ready.__contains__,lambda i:i,lambda i:i,combine)
        for i in range(17):
            q.admit(i,False)
        self.assertFalse(merged)
        ready.add(0)
        q.pump()
        self.assertIsNotNone(q.work[16])
        self.assertFalse(merged)
        ready.update(range(17))
        q.pump()
        self.assertEqual(merged,[(i,i+1) for i in range(4,16,2)])
        self.assertEqual([i for _,i in q.work],list(range(17)))
        calls = [[i,0,10+i,11+i,64] for i in range(1,5)]+[[20,0,21,22,64]]*2
        row = dict(merge_limit=2,admissions=list(range(1,7)),calls=calls)
        self.assertEqual(verify_queue(row),0)
        calls[5] = [20,0,22,23,64]
        with self.assertRaisesRegex(ValueError,"invalid merge"):
            verify_queue(row)
