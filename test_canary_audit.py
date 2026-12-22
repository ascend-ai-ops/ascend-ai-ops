import unittest
from canary_audit import check,read

PIN="349d140d1894c4ff477515cdd6d1ddc31b299b21"


class ServingEvidence(unittest.TestCase):
    def test_receipt(self):
        self.assertEqual(check(read(),PIN)["regression"]["errors"],[20])

    def test_excess_traffic(self):
        for case,number in ((0,10),(1,24),(1,30),(2,20)):
            d=read()
            row=d["runs"][case]["events"][number-1]
            row[4]=row[5]="candidate" if not case else "next"
            with self.assertRaises(ValueError):
                check(d,PIN)

    def test_primary_and_policy(self):
        d=read()
        d["runs"][2]["events"][19][3]="auto"
        with self.assertRaises(ValueError):
            check(d,PIN)
        d=read()
        d["runs"][1]["primary"]["revision"]="next"
        with self.assertRaises(ValueError):
            check(d,PIN)
