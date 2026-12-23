from unittest import TestCase

from method_evidence import REV,diagnose,load,replay,summary
from sharing_method_review import compare


class ArchivedMethod(TestCase):
    def test_actions_and_proposer_have_distinct_verdicts(self):
        data = load()
        result = replay(data)
        self.assertEqual((result["gains"],result["method"],result["release"]),([0,0,2],"keep-P0",False))
        for m,clear,wins in (("P0",6,4),("P1",8,6)):
            v = result["results"][m]
            self.assertEqual((v["clear"],v["wins"],v["action"]),(clear,wins,"restore-free"))
        report = summary(result)
        for role,n,p in (("base",3550,746),("P0",3526,753),("P1",3955,810)):
            t = report["totals"][role]
            self.assertEqual((t["timely"],t["protected"]),(n,p))
        d = diagnose(data)
        self.assertEqual([d[g]["all_below_floor"] for g in "ABC"],[True,True,False])
        self.assertEqual(d["A"]["step_ranges"]["free"],[79,87])
        self.assertEqual(d["C"]["step_ranges"]["both"],[108,120])
        self.assertEqual(sum("floor" in w["veto"] for w in report["failed"]),48)

    def test_raw_placement_tamper(self):
        data = load()
        data["samples"]["A"]["trials"][0]["receipt"]["cpus"] = []
        self.assertRaisesRegex(ValueError,"unrecognized holdout",replay,data)
        self.assertRaisesRegex(ValueError,"placement not applied",compare,
                               data["samples"],data["proposal"],REV,data["key"])

    def test_reused_execution_host(self):
        data = load()
        data["samples"]["B"]["host"] = data["samples"]["A"]["host"]
        self.assertRaisesRegex(ValueError,"reused host",compare,
                               data["samples"],data["proposal"],REV,data["key"])
