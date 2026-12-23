import unittest
from slot_protocol import ARMS,MS,REGIMES,close_at,contract,design,sha


class SlotProtocol(unittest.TestCase):
    def test_fixed_envelope(self):
        seal = contract("rev","run")
        self.assertFalse(seal["release"])
        self.assertEqual(seal["service"]["train_wait_ms"],75)
        windows = design(7,"a")+design(8,"b")
        self.assertEqual(len(set(sha(row) for row in windows)),16)
        for scenario in REGIMES:
            group=[r for r in windows if r["scenario"]==scenario]
            for arm in ARMS:
                self.assertEqual(sorted(r["order"].index(arm) for r in group),[0,1,2,3])
            for case in group:
                self.assertEqual(case["due"],sorted(set(case["due"])))
                self.assertTrue(case["due"][0]==0 and case["due"][-1]<seal["duration_ns"])
                self.assertLessEqual(close_at("yield",case["notice"],case["arrival"]),case["arrival"])
                self.assertEqual(close_at("reserve",case["notice"],case["arrival"]),0)
                self.assertEqual(close_at("snapshot",case["notice"],case["arrival"]),900*MS)
