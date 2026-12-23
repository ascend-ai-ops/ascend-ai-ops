from copy import deepcopy
from unittest import TestCase

from dispatch_policy import Ready,stream,POLICIES
from dispatch_proposal import seal
from dispatch_review import verify_seal,replay,score


class Scheduling(TestCase):
    def test_a_retry_cannot_skip_unfinished_originals(self):
        q = Ready([[0,2,0,False],[1,5,1,False],[2,2,0,True]],"retry")
        self.assertEqual([q.choose(10) for _ in range(3)],[0,2,1])
        bad = [[10,2],[11,0],[12,1]]
        self.assertRaises(ValueError,replay,q.items,bad,[[2,10,11],[0,11,12],[1,12,13]],"retry")

    def test_review_rebuilds_the_ordinals(self):
        for case in ("burst","retry","quota"):
            items = stream(100,case)
            for policy in ("fifo",*POLICIES):
                queue = Ready(items,policy)
                finish = 0
                records = []
                for _ in items:
                    tick = max(queue.next_due(),finish)
                    i = queue.choose(tick)
                    finish = tick+600000
                    records.append([items[i][0],tick+7,finish,None])
                self.assertEqual(len(replay(items,queue.trace,records,policy)),240)
                queue.trace[2][1] = queue.trace[0][1]
                self.assertRaises(ValueError,replay,items,queue.trace,records,policy)

    def test_seal_and_budget(self):
        record = seal("rev","key")
        verify_seal(record,"rev","key")
        self.assertEqual([p["used"] for p in record["proposals"].values()],[8640]*2)
        for what in ("method","goal"):
            changed = deepcopy(record)
            if what=="goal":
                changed["goal"]["deadline_ns"] += 1
            else:
                changed["proposals"]["P1"]["selection"] = "fifo"
            self.assertRaises(ValueError,verify_seal,changed,"rev","key")

    def test_wait_cannot_buy_a_lost_tenant_or_learner(self):
        base = dict(protected=[0,5],timely=18,tenants=[9,9],retried_on_time=4,steps=20,
                    matches=32,p95_ns=15_000_000,peak=10,elapsed=10,wait=100)
        faster = dict(base,wait=89)
        self.assertTrue(score(base,faster)["win"])
        for changes in [dict(tenants=[8,10]),dict(protected=[0]),dict(steps=17),
                        dict(retried_on_time=3),dict(peak=12),dict(elapsed=12)]:
            self.assertFalse(score(base,dict(faster,**changes))["win"])
