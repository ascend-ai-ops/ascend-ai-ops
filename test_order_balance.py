from hashlib import sha256
import json
from pathlib import Path
import unittest
from lease_bill import match_epochs
from order_review import audit


class OrderBalance(unittest.TestCase):
    def test_cancelled_attempt(self):
        raw=Path(__file__).with_name("examples").joinpath("order-51272153856.json").read_bytes()
        self.assertEqual(sha256(raw).hexdigest(),"340733edf8daf6ab569f43e539e7e87e84851f266956f72fd3e997cdd0776851")
        data=json.loads(raw)
        run="51272153856-1"
        result=audit(data,"8059a9c5fef3b967e7f3877f6464a743c841ddbe",run)
        self.assertEqual(result["billing"],["pending","pending","matched","matched"])
        meter=data["order"]["meter"]
        def check(rows):
            return match_epochs(data["steps"],data["leases"],run,rows)
        self.assertEqual(check(meter[::-1]),"matched")
        self.assertEqual(check(meter[:5]),"pending")
        extra=dict(meter[5],line=dict(meter[5]["line"],event="second-credit"))
        self.assertEqual(check(meter+[extra]),"conflict")
