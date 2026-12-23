from dataclasses import replace
import unittest
from domain_ops import Resource,DEMAND,plan,affected
from checkpoint_lab import experiment
from checkpoint_review import audit


class Paths(unittest.TestCase):
    def setUp(self):
        self.resources={k:Resource(k,k,u,4*n,n,"shared",2) for k,(u,n) in DEMAND.items()}
        self.paths={"east":list(DEMAND),"west":[k if k!="port" else "backup" for k in DEMAND]}
        self.resources["backup"]=replace(self.resources["port"],name="backup")

    def decide(self,stable=True):
        return plan(self.paths,self.resources,"blue",True,stable)

    def test_shared(self):
        self.assertEqual(affected(self.paths,"metadata"),["east","west"])
        for key in ("controller","mount","volume","metadata"):
            original=self.resources[key]
            self.resources[key]=replace(original,free=original.reserve)
            self.assertEqual(self.decide()["mode"],"hold")
            self.resources[key]=original

    def test_path_change(self):
        self.assertEqual(self.decide()["mode"],"lab-candidate")
        self.resources["backup"]=replace(self.resources["backup"],age_s=20)
        self.assertEqual(self.decide(False)["path"],"east")
        self.assertEqual(self.decide(False)["mode"],"schedule")
        self.resources["port"]=replace(self.resources["port"],tenant="red")
        self.assertEqual(self.decide()["mode"],"hold")
        self.assertEqual(plan(self.paths,self.resources,"blue",False,True)["reason"],"authorization")

    def test_calibration(self):
        d=dict(experiment(125),commit="local")
        self.assertEqual([x["false_accept"] for x in audit(d,"local")],[10,3,0])
        d["held"][0]["resumed"]=[0,0]
        with self.assertRaises(ValueError):
            audit(d,"local")
