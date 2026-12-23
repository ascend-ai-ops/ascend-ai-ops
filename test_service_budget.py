from dataclasses import replace
import unittest

from service_budget import budget, Observation


class ServiceBudget(unittest.TestCase):
    def test_bound(self):
        now = 4_000_000_000
        signal = Observation("west",2,now-100,36_000_000)
        def decide(obs, ceiling=400_000_000):
            return budget("west",2,now,obs,ceiling)
        self.assertEqual(decide(signal),36_000_000)
        for change in (dict(route="east"),dict(epoch=1),dict(at_ns=now+1),dict(at_ns=now-1_500_000_001)):
            self.assertEqual(decide(replace(signal,**change)),400_000_000)
        self.assertEqual(decide(None),400_000_000)
        for ceiling in (0,True,35_000_000,400_000_001,None):
            self.assertIsNone(decide(signal,ceiling))
        self.assertIsNone(decide(replace(signal,ns_per_16k=False)))
