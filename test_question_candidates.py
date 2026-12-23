import unittest

from cut_review import fingerprint
from question_candidates import conflicts,load,propose,replay


class Questions(unittest.TestCase):
    def test_redacted_question(self):
        data = replay(load())
        before = fingerprint(data)
        result = propose(data)
        self.assertEqual(fingerprint(data),before)
        self.assertEqual([(v["reason"],v["occurrences"]) for v in result],[("protected",1)])
        q, = result
        self.assertEqual(set(q),{"reason","question","occurrences","status","new_draw_required","release"})
        self.assertTrue(q["new_draw_required"])
        self.assertFalse(q["release"])
        self.assertEqual(q["status"],"needs-review")
        data["evidence"]["B"]["quota/joint/torch"]["votes"]["P1"]["veto"] = []
        with self.assertRaises(ValueError):
            propose(data)

    def test_aggregate_blind_spots(self):
        a = dict(tenants=[3,3],timely=6,protected=[5,10],produced=7)
        self.assertEqual(list(conflicts(a,a)),[])
        self.assertEqual(list(conflicts(a,dict(a,tenants=[2,5],timely=7,protected=[10,15]))),
                         ["protected","tenant"])
        self.assertEqual(list(conflicts(a,dict(a,tenants=[2,3],timely=5))),["delivery"])
        with self.assertRaises(ValueError):
            list(conflicts(a,dict(a,tenants=[1])))
