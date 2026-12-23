from unittest import TestCase

from takeover_evidence import TRIALS,load,study
from takeover_review import compare,inspect


class RecoveryEvidence(TestCase):
    def test_reproduce_decisions_and_trace_reasons(self):
        summary = study()
        self.assertFalse(summary["release"])
        self.assertEqual(summary["rewind"]["net"],3)
        self.assertEqual(summary["reports"]["51435203201"]["veto"],[["A","memory"],["B","memory"]])
        self.assertTrue(summary["reports"]["51436333113"]["paired_gate"])
        self.assertIn(dict(run="51436333113",host="A",kind="late_pair",mode="cold",
                           stage="reply",interval_ns=168331979,write_overlap_ns=164619110),
                      summary["hypotheses"])
        for group in summary["reports"].values():
            self.assertFalse(group["release"])
            for trials in group["results"].values():
                for trial in trials.values():
                    self.assertEqual((trial["billed"],trial["training"]),(528,4))

    def test_cannot_move_evidence_between_launch_protocols(self):
        for number in TRIALS:
            orders,sha,key,bounded = load(number)
            with self.assertRaises(ValueError):
                compare(orders,sha,key,bounded=not bounded)
            with self.assertRaises(ValueError):
                compare({"A":orders["B"],"B":orders["A"]},sha,key,bounded=bounded)

    def test_reject_wrong_volume_history_clock_or_host_exit(self):
        for number in TRIALS:
            orders,sha,key,bounded = load(number)
            data = orders["A"]["warm"]
            w = data["meter_overlap"]["writer"]
            h = w["handoff"]
            v = data["volume_check"]
            mutations = [(h["anchor"],"billed",4),(h["anchor"],"rows",20),
                         (h["history"][4],1,1),(h["first"],"exit",0),
                         (h,"rejected",h["confirmed"]),(h["io"]["marks"][2],0,1),
                         (h["io"],"size",0),(v,"read_only",False),(v,"load_digest","other"),
                         (v["rows"][0],4,8),(v["file"],1,1),(v["authority"][0],2,1),
                         (v["entries"][0],1,"different")]
            if bounded:
                mutations.extend([(data["containers"][1],6,"0"),(data["containers"][1],2,"67108864"),
                                  (data["containers"][0],1,"2000000000"),
                                  (h["second"],"cap",1),(w["chunks"][6]["usage_sample"],"at",1)])
            for obj,index,bad in mutations:
                old,obj[index] = obj[index],bad
                with self.subTest(number=number,key=index),self.assertRaises(ValueError):
                    inspect(data,sha,data["order"]["run"],"warm",bounded=bounded)
                obj[index] = old
