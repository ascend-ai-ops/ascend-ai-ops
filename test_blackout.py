import unittest
from blackout_review import recovery


class MonitorTest(unittest.TestCase):
    def test_recovery_requires_two_distinct_generations(self):
        first = dict(at=10,epoch=[2],online=[0],training=[1],up=[1],failed=1)
        second = dict(first,at=20,epoch=[3])
        self.assertTrue(recovery([first,second]))
        self.assertFalse(recovery([second]))
        self.assertFalse(recovery([second,second]))
        for key,value in dict(at=10,epoch=[2],online=[1],training=[],up=[0],failed=0).items():
            self.assertFalse(recovery([first,dict(second,**{key:value})]))
