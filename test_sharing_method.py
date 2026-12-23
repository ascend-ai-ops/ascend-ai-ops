from unittest import TestCase

import controller_evidence as controller
from sharing_draw import LABELS,design
from sharing_proposal import BUDGET,GOAL,METHODS,policy,prior,verify
from sharing_method_review import judge,score


class Proposal(TestCase):
    def test_held_controller(self):
        data = controller.load()
        result = controller.replay(data)
        self.assertEqual((result["legacy_opens"],result["restored_opens"]),(1,0))
        data["orders"]["handoff"]["state"]["phase"] = "screening"
        self.assertRaises(ValueError,controller.replay,data)

    def test_precommit(self):
        data = prior()
        methods = {k:policy(data,k) for k in METHODS}
        proposal = dict(rev="rev",key="run",goal=GOAL,methods=methods,
                        cpu_ns=dict(P0=1,P1=2),source=controller.parent())
        verify(proposal,"rev","run",data)
        self.assertEqual([methods[k]["selection"] for k in METHODS],["nice","both"])
        for i in range(3):
            self.assertEqual({design(g,proposal)[i] for g in LABELS},{"nice","both","free"})
        proposal["cpu_ns"]["P0"] = BUDGET["cpu_limit_ns"]+1
        self.assertRaises(ValueError,verify,proposal,"rev","run",data)
        proposal["cpu_ns"]["P0"] = 1
        proposal["goal"] = dict(GOAL,step_change=12)
        self.assertRaises(ValueError,verify,proposal,"rev","run",data)

    def test_floor_and_method_cost(self):
        a = dict(timely=180,p95_ns=3,tenants=[90,90],protected=[0],duration_ns=100,steps=100,peak=7,elapsed=50)
        self.assertTrue(score(a,dict(a,duration_ns=90))["win"])
        self.assertEqual(score(a,dict(a,steps=99,duration_ns=80))["veto"],["floor"])
        def item(n,cost):
            return dict(action="retest",draws={g:dict(wins=n) for g in LABELS},charge_ns=cost)
        self.assertEqual(judge(dict(P0=item(4,100),P1=item(5,110)))["method"],"retest-P1")
        self.assertEqual(judge(dict(P0=item(4,100),P1=item(5,111)))["method"],"keep-P0")
        self.assertEqual(judge(dict(P0=item(4,100),P1=item(4,100)))["method"],"keep-P0")
