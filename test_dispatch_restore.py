import unittest
from copy import deepcopy

from proposal_replay import load,order,replay
from dispatch_restore import Revert,simultaneous
from dispatch_restore_review import replay as check


class Withdrawals(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.decision = order()

    def test_replay(self):
        data = load()
        self.assertEqual(data["decision"]["paired_gain"],[2,-2])
        data["selection"]["proposals"]["P1"]["selection"] = "retry"
        with self.assertRaises(ValueError):
            replay(data)

    def test_order(self):
        for invalid in (dict(release=True),dict(method="repeat-P1"),dict(policy="repeat"),
                        dict(goal="other"),dict(choices={"P1":"protected","P0":"protected"})):
            with self.assertRaises(PermissionError):
                Revert([],dict(self.decision,**invalid),"method",[])

    def test_both_orders(self):
        for first in ("policy","method"):
            items = simultaneous(67)
            log,records = [],[]
            q = Revert(items,self.decision,first,log)
            ticket = q.ticket("method")
            last = 0
            for _ in items:
                tick = max(last,q.next_due())
                idx = q.choose(tick)
                last = tick+100_000
                records.append([items[idx][0],tick+1,last,None])
            self.assertEqual(q.recommend(ticket),"withdrawn")
            self.assertEqual(q.recommend(q.ticket("method")),"retry")
            self.assertEqual(q.policy,"fifo")
            with self.assertRaises(PermissionError):
                q.revoke("method",ticket)
            ordered = check(items,q.trace,records,log,first,self.decision)
            self.assertEqual(sorted(ordered),items)
            for field in ("before","valid","previous_offer","offer","backlog","selected","replay"):
                bad = deepcopy(log)
                bad[0][field] = None
                with self.assertRaises(ValueError):
                    check(items,q.trace,records,bad,first,self.decision)
            q.trace[-1][1] = q.trace[-2][1]
            with self.assertRaises(ValueError):
                check(items,q.trace,records,log,first,self.decision)

    def test_live_rollback(self):
        from withdrawal_evidence import audit,read,replay as verify
        b = read()
        result = verify(b)
        self.assertEqual((result["attempts"],result["unique"],result["withdrawals"]),(960,720,8))
        self.assertEqual(sum(v["timely"] for v in result["cells"].values()),572)
        self.assertFalse(result["release"])
        b["result"]["withdrawals"][0][0]["valid"]["policy"] = True
        with self.assertRaises(ValueError):
            verify(b)
        with self.assertRaises(ValueError):
            audit(b["result"],b["sha"],b["key"])
