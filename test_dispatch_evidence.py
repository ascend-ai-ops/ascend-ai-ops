from copy import deepcopy
import unittest

from dispatch_evidence import LIVE,OVERLAP,TURN,monitor,repeat,stress
from pressure_archive import capture
from handoff_review import source_review


class Counterexamples(unittest.TestCase):
    def test_earlier_losses_and_unpredicted_delay(self):
        r = repeat()
        self.assertEqual((len(r["targets"]),sum(r["targets"].values())),(4,0))
        self.assertEqual([(e["window"],e["index"]) for e in r["added"]],
                         [(117,i) for i in range(58,64)])
        self.assertEqual(r["added"][0]["first_late"],"checked")
        self.assertLess(r["added"][0]["elapsed_ns"]["dispatch"],1_000_000)
        self.assertEqual(r["reviews"]["borrow"]["status"],"review")

    def test_simultaneous_slow_writes_reverse_the_choice(self):
        r = stress()
        self.assertEqual((r["second_diverted"],r["both_busy"],r["injected_second"]),(18,18,72))
        self.assertEqual(len(r["priority_losses"]),10)
        self.assertEqual(r["modes"]["guarded"]["priority"],0)
        self.assertTrue(all(x["status"]=="reject" for x in r["reviews"].values()))
        self.assertIn("shared/transport_single/ordinary_missed",r["reviews"]["guarded"]["reasons"])

    def test_reject_missing_second_wait(self):
        seal,a,_,_,_ = capture(OVERLAP,"overlap")
        row = next(row for row in a["records"] if sum("flush" in e for e in row["events"])==2)
        event = [e for e in row["events"] if "flush" in e][-1]
        event["flush"][2] = event["flush"][1]
        with self.assertRaisesRegex(ValueError,"file barrier"):
            source_review(seal,a,OVERLAP[1],OVERLAP[0],paired="overlap")


class Supervision(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixed,cls.source,_,_,_ = capture(LIVE,"live")

    def test_failures_and_recovery(self):
        report = monitor()
        self.assertEqual(report["transitions"]["reserve"],1)
        timeline = report["timeline"]
        self.assertEqual([e["window"] for e in timeline if e["lost"]],[6,14])
        self.assertEqual([e["window"] for e in timeline if not e["up"]],[3,4,5,6,8])
        self.assertEqual([e["diverted"] for e in timeline if not e["up"]],[1,0,0,0,0])
        self.assertEqual([e["window"] for e in timeline if e["choice"]["manual"]],[10,11])
        self.assertFalse(timeline[10]["choice"]["applied"])
        self.assertEqual(timeline[11]["choice"]["streak"],1)
        self.assertEqual(timeline[13]["free"],0)

    def test_deny_stale_replayed_or_unmatched_observations(self):
        def mutate(source,n,fields,value):
            obj = source["records"][n-1]
            for key in fields[:-1]:
                obj = obj[key]
            obj[fields[-1]] = value
        for n,path,value,why in [
            (2,("frame","observed","token"),0,"monitor envelope"),
            (3,("frame","fallback","replies",0,0),"other","backup receipt"),
            (4,("routing","reason"),"reserve","policy replay"),
            (5,("frame","fallback","withdrawn"),False,"backup receipt"),
            (8,("frame","failures"),0,"scrape evidence"),
            (11,("routing","manual"),False,"policy replay"),
            (14,("frame","probe","free"),1,"monitor envelope")]:
            with self.subTest(n=n):
                src = deepcopy(self.source)
                mutate(src,n,path,value)
                with self.assertRaisesRegex(ValueError,why):
                    source_review(self.fixed,src,LIVE[1],LIVE[0],paired="live")

    def test_reordering_uses_one_writer(self):
        r = monitor(TURN,"turn")
        self.assertEqual(r["turn"]["status"],"review")
        self.assertFalse(r["turn"]["release"])
        for label,group in r["cost"].items():
            self.assertEqual({x["reverse"] for x in group["turn"]},{True,False})
            self.assertTrue(all(t["served"] and t["swapped"] for t in group["turn"]))
            self.assertFalse(any(t["swapped"] for t in group["shared"]))
            self.assertEqual(sum(t["served"] for t in group["shared"]),0 if label.endswith("slow") else 2)
            if label.endswith("clear"):
                self.assertTrue(all(t["accepted"] and t["ordinary_ns"]<=25_000_000 for t in group["turn"]))

        for arm,average in (("shared",3.74),("turn",14.42)):
            values = [x["ordinary_ns"] for label,g in r["cost"].items()
                      if label.endswith("/clear") for x in g[arm]]
            self.assertEqual(len(values),4)
            self.assertAlmostEqual(sum(values)/4_000_000,average,places=2)

    def test_no_secondary_and_unchanged_lease(self):
        fixed,a,_,_,_ = capture(TURN,"turn")
        item = next(row for row in a["records"] if "turn_start" in row["events"][15])
        item["events"][15]["turn_until"] += 1
        with self.assertRaisesRegex(ValueError,"invalid local hold"):
            source_review(fixed,a,TURN[1],TURN[0],paired="turn")
        item["events"][15]["turn_until"] -= 1
        item["events"][16]["limit"] += 1
        with self.assertRaisesRegex(ValueError,"unauthorized route"):
            source_review(fixed,a,TURN[1],TURN[0],paired="turn")
