from unittest import TestCase

from clock_review import DEADLINE
from dispatch_policy import Ready
from dispatch_restore import simultaneous
from quota_cadence import Monitor,PERIODS,STAT,plan
from quota_cadence_review import counters,vote


class Period(TestCase):
    def test_balanced(self):
        for label,sequence in PERIODS.items():
            self.assertEqual(sequence,sequence[::-1])
            self.assertEqual(set(sequence),{1000,10000})
            self.assertEqual(plan(22,0),plan(22,1))
            self.assertEqual(plan(22,0),plan(22,3)[::-1])

    def test_bracketing(self):
        rows = simultaneous(32)
        monitor = Monitor(rows)
        q = Ready(rows,"protected")
        last,records = 0,[]
        def sample(window,index,tick):
            monitor.snapshots[window].append([index,tick,tick+100,dict.fromkeys(STAT,len(q.trace))])
        monitor.sample = sample
        for _ in rows:
            t = max(last,q.next_due())
            i = q.choose(t)
            monitor.before(0,i,t+100)
            records.append([rows[i][0],t+300,t+3000,None])
            monitor.after(0,i,t+3100)
            last = t+4000
        w = dict(dispatch=q.trace,stats=monitor.snapshots[0],records=records)
        self.assertEqual(counters(w,rows)["read_ns"],200)
        w["stats"][1][-1]["nr_throttled"] = 0
        self.assertRaises(ValueError,counters,w,rows)

    def test_no_credit_for_throttling_alone(self):
        a = dict(timely=180,protected=[10],tenants=[90,90],steps=100,p95_ns=DEADLINE,elapsed=100,peak=100)
        self.assertEqual(vote(a,a),[])
        b = dict(a,timely=179,protected=[],steps=89,peak=111)
        self.assertEqual(vote(a,b),["deadline","service","learning","cost"])
