from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import unittest

from order_review import audit
from order_planning import stable


def archive(run,digest):
    raw = Path(__file__).with_name("examples").joinpath(f"order-{run}.json").read_bytes()
    if sha256(raw).hexdigest()!=digest:
        raise ValueError("order archive changed")
    return json.loads(raw)


class RecoveredOrder(unittest.TestCase):
    def test_recovered(self):
        data = archive("51358527103","6ef26caffd86069cef0730c839f04e8a0e4dc886e0dcac1cf2602b27aad7099b")
        def check(row):
            return audit(row,"3277e25ed466b1090d104d611a0f8d66f17c227c","51358527103-1")
        result = check(data)
        self.assertEqual((result["recovery_gap_ns"],result["restarted_pair_ns"]),(43524256,58182819))
        self.assertEqual((result["alarms"],result["late"],result["rejected_replays"]),(8,0,5))
        for error in ("pid","same","empty","extra","wrong","scope","missing"):
            changed = deepcopy(data)
            journal = changed["dispatch"]
            lookup, = [r for r in journal["events"] if r["op"]=="lookup"]
            if error=="pid":
                lookup["pid"] = journal["exits"][0][0]
            if error=="same":
                journal["exits"][1][0] = journal["exits"][0][0]
            if error=="empty":
                lookup["receipt"] = None
            if error=="extra":
                journal["events"].append(lookup)
            if error=="wrong":
                journal["entries"][0][2] = "claimed"
            if error=="scope":
                journal["scope"][0] = "red"
            if error=="missing":
                del changed["dispatch"]
            with self.subTest(error=error),self.assertRaises(ValueError):
                check(changed)

    def test_stability_requires_two_checks_with_reserved_capacity(self):
        start = dict(up=[1],epoch=[5],free=[2,1,0],online=[0],training=[1],failed=3,at=100)
        end = dict(start,epoch=[6],at=200)
        self.assertTrue(stable([start,end],201))
        self.assertFalse(stable([start],201))
        self.assertFalse(stable([start,end],1_000_000_200))
        for change in (dict(epoch=[5]),dict(up=[0]),dict(failed=4),dict(free=[1,1,0]),
                       dict(at=100),dict(online=[1]),dict(training=[0])):
            self.assertFalse(stable([start,dict(end,**change)],201))
