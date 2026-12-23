from copy import deepcopy
from unittest import TestCase
from meter_evidence import TRIALS,load,study,assess
from meter_review import compare,inspect_order


class MeterEvidence(TestCase):
    def test_budget_and_authority_are_independent(self):
        reports = study()
        self.assertEqual(set(reports),{"separate","sliced"})
        for candidate,trial in reports.items():
            self.assertTrue(trial["paired_gate"])
            self.assertEqual([r["review"] for r in trial["policies"]],
                             [False,False,True,True] if candidate=="separate" else [False,True,False,True])
        for candidate,report in reports.items():
            self.assertFalse(report["release"])
            self.assertEqual(set(report["results"]),{"A","B"})
            for pair in report["results"].values():
                for row in pair.values():
                    self.assertEqual(row["usage"],528)
                    self.assertEqual(row["units"],4)
                    self.assertEqual(len(row["ordinary_ns"]),20)
                    self.assertEqual(sum(row["parts_ns"].values()),row["alarm_ns"][1])
            self.assertFalse(assess(report,candidate,extra_file=True,limit_ms=1)["review"])
            denied = assess(report,candidate,extra_file=False,limit_ms=500)
            self.assertEqual("file_not_authorized" in denied["veto"],candidate=="separate")
            bad = deepcopy(report)
            bad["paired_gate"] = False
            self.assertFalse(assess(bad,candidate,extra_file=True,limit_ms=500)["review"])

    def test_host_order_and_trace_binding(self):
        for candidate in TRIALS:
            orders,rev,key = load(candidate)
            altered = deepcopy(orders)
            altered["B"]["shared"]["state_audit"]["machine"]["boot"] = orders["A"]["shared"]["state_audit"]["machine"]["boot"]
            with self.assertRaises(ValueError):
                compare(altered,rev,key,sliced=candidate=="sliced")
            with self.assertRaises(ValueError):
                compare(dict(A=orders["B"],B=orders["A"]),rev,key,sliced=candidate=="sliced")
            for layout,d in orders["A"].items():
                m = d["meter_overlap"]
                changes = [
                    (m["finish"][0],0,"stale"),(m["finish"][0],1,0),
                    (m["finish"][0],3,1 if layout=="separate" else None),
                    (m["finish"][0],4,1),(m["writer"],"replay",1),
                    (m["writer"],"ending",m["writer"]["start"]+1),
                    (m["rows"][3],0,"blue"),(m["rows"][2],4,0),
                    (m["files"][1],0,-1),(m["after"],"tid",0),
                    (m["after"],"cpu",m["before"]["cpu"]+10**12)]
                if layout=="sliced":
                    c = m["writer"]["chunks"]
                    changes.extend([(c[2],"visible",4),(c[-1],"visible",0),
                                    (c[1],"start",c[0]["start"]),(m,"ack",1)])
                for obj,k,v in changes:
                    old,obj[k] = obj[k],v
                    with self.subTest(layout=layout,key=k),self.assertRaises(ValueError):
                        inspect_order(d,rev,key+"-A-"+layout,layout)
                    obj[k] = old
