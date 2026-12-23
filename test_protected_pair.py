from dataclasses import replace
from unittest import TestCase
from domain_ops import Binding,DEMAND,Resource,protected_pair


class ProtectedPaths(TestCase):
    def setUp(self):
        self.paths,self.inventory,self.links = {},{},{}
        for site in ("east","west"):
            self.paths[site] = []
            for kind,(unit,n) in DEMAND.items():
                resource = site+"-"+kind
                self.paths[site].append(resource)
                self.inventory[resource] = Resource(resource,kind,unit,4*n,n,"shared",1)
                self.links[resource] = Binding("v1",1,(site,))

    def run_plan(self,stable=True,authorized=True):
        result = protected_pair(self.paths,self.inventory,self.links,"v1","blue",authorized,stable)
        self.assertIs(result["apply"],False)
        return result

    def test_independent_capacity(self):
        self.assertEqual(self.run_plan()["protected_streams"],3)
        self.assertEqual(self.run_plan()["mode"],"lab-candidate")
        self.assertEqual(self.run_plan(False)["mode"],"schedule")
        self.inventory["east-port"] = replace(self.inventory["east-port"],free=1600)
        self.assertEqual(self.run_plan()["protected_streams"],1)
        self.assertEqual(self.run_plan()["mode"],"schedule")

    def test_distinct_assets_common_failure(self):
        for kind,hazard in (("port","duct"),("controller","shelf"),("mount","metadata")):
            for site in self.paths:
                self.links[site+"-"+kind] = Binding("v1",1,(site,hazard))
            result = self.run_plan()
            self.assertEqual(result["mode"],"hold")
            self.assertIn(hazard,result["conflicts"][0]["groups"])
            self.assertFalse(result["conflicts"][0]["resources"])
            for site in self.paths:
                self.links[site+"-"+kind] = Binding("v1",1,(site,))

    def test_no_unknown_or_stale_dependencies(self):
        link = self.links.pop("east-port")
        self.assertEqual(self.run_plan()["mode"],"hold")
        for change in (dict(groups=()),dict(groups=(" ",)),dict(age_s=16),dict(revision="v2")):
            self.links["east-port"] = replace(link,**change)
            self.assertEqual(self.run_plan()["mode"],"hold")
        self.links["east-port"] = link
        self.assertEqual(self.run_plan(authorized=False)["reason"],"authorization")
        self.inventory["east-controller"] = replace(self.inventory["east-controller"],tenant="red")
        self.assertEqual(self.run_plan()["mode"],"hold")

    def test_reselect_from_three(self):
        self.paths["west"][0] = "east-compute"
        self.assertEqual(self.run_plan()["conflicts"][0]["resources"],["east-compute"])
        self.paths["north"] = []
        for item in self.paths["east"]:
            other = item.replace("east","north")
            self.paths["north"].append(other)
            self.inventory[other] = replace(self.inventory[item],name=other)
            self.links[other] = Binding("v1",1,("north",))
        self.assertEqual(self.run_plan()["paths"],["east","north"])
