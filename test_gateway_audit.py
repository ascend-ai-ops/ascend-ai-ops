import unittest
from gateway_audit import receipt, check_gateway

SHA = "da6b239b61e26f8610d420cdefb6fee6f2bae211"


class GatewayTest(unittest.TestCase):
    def test_verified(self):
        self.assertEqual(check_gateway(receipt("proxy"), SHA),
                         dict(delivered=70,rejected=11,samples={"cap":3,"drain":1},during_drain=20))

    def test_reject(self):
        for case in ("duplicate","peer","early","route","reply","release","protected","sequence"):
            with self.subTest(case=case), self.assertRaises(ValueError):
                data = receipt("proxy")
                rows = data["ledger"]["calls"]
                if case=="duplicate":
                    data["backend"].append(data["backend"][0])
                if case=="peer":
                    next(r for r in data["responses"] if r[3]["status"]=="duplicate")[2]="unknown"
                if case=="early":
                    rows[49][7] = rows[50][7]
                if case=="route":
                    rows[59][5]="next"
                if case=="reply":
                    data["responses"][0][3]["label"]="other"
                if case=="release":
                    data["release"]=True
                if case=="protected":
                    next(r for r in rows if r[4])[4]=0
                if case=="sequence":
                    rows[0][3]=2
                check_gateway(data,SHA)
