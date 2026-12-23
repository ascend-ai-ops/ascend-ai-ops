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

    def test_live_deployment_plans(self):
        source = archive("51359342491","cd29e8de659aa2a2739d6d76edd40c4b847c25700df2fd731e798c30e2f531ab")
        def check(data):
            return audit(data,"3444a5564e858c624fbd1063a59702b2bc6d2fa6","51359342491-1")
        summary = check(source)
        self.assertEqual([summary[k] for k in ("snapshot_candidates","deployment_candidates",
                                              "reuse_candidates","applied")],[4,1,6,0])
        self.assertEqual((summary["late"],summary["rejected_replays"],summary["training_units"]),(0,5,4))
        for case in ("missing","compiler","early","capacity","frame","freeze","return",
                     "automatic","clock","bind","deadline","route","grant"):
            data = deepcopy(source)
            payload = data["planning"]
            rows = payload["track"]
            if case=="missing":
                del data["planning"]
            elif case=="compiler":
                payload["compiler"]="0"*64
            elif case=="early":
                rows[8]["plans"]["deploy"] = rows[9]["plans"]["deploy"]
            elif case=="capacity":
                rows[5]["free"][0] = 3
            elif case=="frame":
                payload["readings"][-1]["failed"] += 1
            elif case=="freeze":
                rows[3]["plans"]["adopt"] = rows[5]["plans"]["adopt"]
            elif case=="return":
                rows[5]["returning"] = 0
            elif case=="automatic":
                rows[9]["plans"]["deploy"]["auto_apply"] = True
            elif case=="clock":
                rows[0]["end"] = rows[0]["start"]
            elif case=="bind":
                rows[5]["policy"][3] = 1
            elif case=="deadline":
                rows[9]["end"] = payload["readings"][-1]["at"]+1_000_000_000
            elif case=="route":
                rows[5]["plans"]["adopt"]["route"] = "https://other.invalid"
            else:
                rows[9]["plans"]["deploy"]["epoch"] = 1
            with self.subTest(case=case),self.assertRaises(ValueError):
                check(data)
