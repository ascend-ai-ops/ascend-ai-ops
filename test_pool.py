import unittest
from pool_review import ready


class PoolTest(unittest.TestCase):
    def test_require_named_capacity(self):
        row = dict(owner="10",alive=False,free=[1,1,0])
        self.assertTrue(ready(row, "10"))
        for state in (dict(alive=True),dict(free=[1,0,0]),dict(free=[0,1,0])):
            self.assertFalse(ready(dict(row,**state),"10"))
        for state in (dict(owner="11"),dict(free=[1,1,1]),dict(free=[2,2,0])):
            with self.assertRaises(ValueError):
                ready(dict(row,**state),"10")
