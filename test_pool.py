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

class PoolReceiptTest(unittest.TestCase):
    def setUp(self):
        from pathlib import Path
        import json
        import hashlib
        from pool_review import audit
        raw = (Path(__file__).parent / "examples" / "pool-51051862875.json").read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), "e6ce446e046baf67532870ee4d52717f9ed5a6f101164faf1d90b6e0ead4ebf5")
        self.data = json.loads(raw)
        self.review = lambda: audit(self.data,"b40a11359dccf182146f50508600fb84790c7812")

    def test_archive(self):
        result = self.review()
        self.assertEqual(result["alarms"], 8)
        self.assertEqual(result["late"], 0)
        self.assertFalse(result["release"])
        side = self.data["states"][1]
        self.assertEqual(side["free"], [1,0,0])
        self.assertFalse(ready(side, self.data["owners"][2]))

    def test_tampering(self):
        rows = self.data
        for obj,key,wrong in [
                (rows["states"][1],"free",[1,1,0]),
                (rows["states"][2],"alive",True),
                (rows["states"][3],"service_alive",False),
                (rows["api"][0],1,rows["owners"][1]),
                (rows["api"][0],2,rows["api"][0][2]+1),
                (rows["alarms"][0],6,[]),
                (rows["alarms"][0],7,True),
                (rows["steps"][2],1,rows["owners"][2]),
                (rows,"stale","accepted"),
                (rows,"auto_promote",True)]:
            with self.subTest(key=key):
                old = obj[key]
                obj[key] = wrong
                with self.assertRaises(ValueError):
                    self.review()
                obj[key] = old
        rows["api"].pop()
        with self.assertRaises(ValueError):
            self.review()

    def test_successful_but_late_alarm(self):
        from pool_review import LIMIT
        # In this receipt the last pair precedes the next snapshot by >250 ms.
        row = self.data["alarms"][-1]
        row[5] = row[2]+LIMIT
        self.assertTrue(self.review()["alarm_budget_met"])
        row[5] += 1
        self.assertEqual(self.review()["late"], 2)
        self.assertFalse(self.review()["alarm_budget_met"])
