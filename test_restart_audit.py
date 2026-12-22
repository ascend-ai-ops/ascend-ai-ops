import unittest
from gateway_audit import receipt
from restart_audit import read_restart, reconcile
from test_gateway_audit import SHA


class RestartTest(unittest.TestCase):
    def test_recovery(self):
        self.assertEqual(reconcile(read_restart(),receipt("proxy"),SHA),
                         {"known":29,"unresolved":["loss/10"],"post_restart_candidates":0})

    def test_mutations(self):
        for case in ("pod","response","manual","grant","candidate","duplicate","retry","result","time"):
            with self.subTest(case=case), self.assertRaises(ValueError):
                d=read_restart()
                if case=="pod":
                    d["pods"][1]=d["pods"][0]
                if case=="response":
                    d["interrupted"]=200
                if case=="manual":
                    d["windows"][1][1][2]+=1
                if case=="grant":
                    d["windows"][1][2][1]="active"
                if case=="candidate":
                    d["rows"][19][2]="next"
                if case=="duplicate":
                    d["backend"].append(["next","loss/10"])
                if case=="retry":
                    d["probes"][0]="ok"
                if case=="result":
                    d["rows"][9][4:]=[d["rows"][9][3]+1,"repair"]
                if case=="time":
                    d["rows"][10][3]=d["windows"][1][0][2]-1
                reconcile(d,receipt("proxy"),SHA)
