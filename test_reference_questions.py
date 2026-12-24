import unittest

from reference_questions import compare,questions


class Reference(unittest.TestCase):
    def test_missing_or_shared(self):
        a = dict(name="e",port={"a"},uplink={"u","v"})
        b = dict(name="w",port={"b"},uplink={"v","w"})
        r = compare(a,b,{"port","uplink"})
        self.assertEqual(r["shared"],["uplink"])
        self.assertEqual(r["action"],"measure-solo")
        for bad in (None,"u",set(),{""},{4}):
            r = compare(a,dict(b,uplink=bad),{"port","uplink"})
            self.assertEqual(r["unknown"],["uplink"])
            self.assertEqual(r["action"],"verify-bindings")
        with self.assertRaises(ValueError):
            compare(a,a,{"port"})

    def test_separate_sources(self):
        q = questions()
        self.assertEqual([k for k,v in q["cpu"].items() if v["shared"]],["B"])
        self.assertEqual(set(q["mount"]),{"normal","restored"})
        self.assertEqual(set(q["simulated_paths"]),{"stable","stable_again"})
        for v in q["mount"].values():
            self.assertEqual(v["shared"],["filesystem"])
            self.assertEqual(v["unknown"],["controller"])
        for v in q["simulated_paths"].values():
            self.assertEqual(v["shared"],["compute","controller","metadata","mount","volume"])
            self.assertEqual(v["unknown"],["uplink"])
        self.assertFalse(q["release"])
