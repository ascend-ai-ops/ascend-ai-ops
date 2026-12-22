import unittest
from reclaim_review import released


class ReleaseTest(unittest.TestCase):
    def test_two_independent_signals(self):
        sample = dict(owner="55",elapsed_ns=5,alive=False,cpu=1)
        self.assertFalse(released("55",[]))
        for state in (dict(cpu=0),dict(alive=True),dict(cpu=0,alive=True)):
            self.assertFalse(released("55",[dict(sample,**state)]))
        self.assertTrue(released("55",[dict(sample,elapsed_ns=1,cpu=0),sample]))
        for state in (dict(owner="56"),dict(elapsed_ns=-1),dict(cpu=2),dict(alive=None)):
            with self.assertRaises(ValueError):
                released("55",[dict(sample,**state)])
        with self.assertRaises(ValueError):
            released("55",[sample,sample])
