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

    def test_flap_invalidates_first_success(self):
        one = dict(at=1,epoch=[2],online=[0],training=[1],up=[1],failed=1)
        two = dict(one,at=10,epoch=[3],failed=2)
        three = dict(two,at=20,epoch=[4])
        self.assertFalse(recovery([one,two]))
        self.assertFalse(recovery([one,dict(two,failed=1,at=2_000_000_002)]))
        self.assertTrue(recovery([one,two,three]))
