import unittest

from factor_methods import METHODS,GOALS,REFERENCE,propose,review,search,comparison
from factor_protocol import ARMS,MODES,SHAPES


def fixture():
    arms = {}
    for arm in ARMS:
        sites = {}
        for site in ("a","b"):
            profiles = {}
            for shape in SHAPES:
                rows = {}
                for mode in MODES:
                    miss = 20
                    if arm=="yield" and mode=="merge":
                        miss = 1 if site=="a" else 19
                    if arm=="reserve" and mode=="bounded":
                        miss = 11
                    rows[mode] = dict(offered=100,miss=miss,ordinary=miss,priority=0,
                                      late=0,updates=48,occupied=0,merged=int(mode=="merge"),overtakes=0)
                profiles[shape] = rows
            sites[site] = profiles
        arms[arm] = dict(groups=sites)
    return dict(arms=arms)


class MethodControls(unittest.TestCase):
    def test_same_budget_distinct_losses(self):
        data = fixture()
        plan = propose(data,dict(run="a"),dict(run="b"))
        for goal in GOALS:
            mean,worst,observed = [plan["selections"][goal][key] for key in METHODS]
            self.assertEqual(observed["explored"],100)
            self.assertEqual(mean["explored"],100)
            self.assertEqual(worst["explored"],100)
            self.assertEqual(mean["board"],worst["board"])
            self.assertEqual(mean["rule"],[["yield","merge"]]*2)
            self.assertEqual(worst["rule"],[["reserve","bounded"]]*2)
        report = review(data,plan)
        self.assertEqual(report["methods"]["delivery"]["worst_regret"]["change"]["status"],"reject")
        self.assertEqual(report["objectives"]["mean"]["change"]["status"],"same")
        self.assertEqual(report["executions"]["delivery"]["mean"]["status"],"review")
        self.assertFalse(report["release"])
        with self.assertRaisesRegex(ValueError,"train on holdout"):
            propose(data,dict(run="a"),dict(run="a"))

    def test_one_host_can_veto_and_restore(self):
        for metric,value in (("ordinary",21),("late",1),("priority",1),("updates",47)):
            data = fixture()
            rule = search(data,"delivery","mean")["rule"]
            data["arms"]["yield"]["groups"]["b"]["burst"]["merge"][metric] = value
            verdict = comparison(data,rule,REFERENCE,"delivery")
            self.assertEqual(verdict["status"],"reject")
            self.assertEqual(verdict["rollback"],REFERENCE)

    def test_new_goal_may_not_buy_worse_service(self):
        data = fixture()
        for shapes in data["arms"]["reserve"]["groups"].values():
            for modes in shapes.values():
                modes["raw"].update(offered=10000,occupied=6000000000)
                modes["bounded"].update(offered=10000,ordinary=21,miss=21)
        verdict = comparison(data,[["reserve","bounded"]]*2,REFERENCE,"occupancy")
        self.assertLess(max(verdict["change_ppm"]),0)
        self.assertEqual(verdict["status"],"reject")

    def test_burst_cannot_certify_unused_paced_merge(self):
        data = fixture()
        for profiles in data["arms"]["yield"]["groups"].values():
            profiles["paced"]["merge"].update(merged=0)
        rule = [["yield","merge"]]*2
        verdict = comparison(data,rule,REFERENCE,"delivery")
        self.assertIn("b/paced/unobserved/merged",verdict["reasons"])
        new = search(data,"delivery","observed")
        self.assertNotEqual(new["rule"][0],["yield","merge"])
