import unittest
from gateway_audit import receipt
from restart_audit import read_restart
from test_gateway_audit import SHA
from usage_audit import audit_usage


class UsageTest(unittest.TestCase):
    def test_incident(self):
        self.assertEqual(audit_usage(receipt("settlement"),read_restart(),SHA),
                         dict(recorded=30,disputed=["loss/10"],invoice="hold",release=False))

    def test_inconsistent(self):
        for case in ("pod","extra","amount","foreign","proof","repeat","route","dispute","epoch","grant"):
            with self.subTest(case=case), self.assertRaises(ValueError):
                d=receipt("settlement")
                r=read_restart()
                if case=="pod":
                    d["pod"]=r["pods"][0]
                if case=="extra":
                    d["usage"].append(d["usage"][9])
                if case=="amount":
                    d["usage"][9][1]=True
                if case=="foreign":
                    d["tickets"][9][1]=d["tickets"][0][1]
                if case=="proof":
                    d["proof"].pop()
                if case=="repeat":
                    d["backend"].append(["next","loss/10"])
                if case=="route":
                    d["held"][-1][3]["revision"]="next"
                if case=="dispute":
                    d["disputes"].clear()
                if case=="epoch":
                    d["actions"][-1][0]=5
                if case=="grant":
                    d["actions"][1]="renewed"
                audit_usage(d,r,SHA)
