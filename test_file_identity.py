from copy import deepcopy
import unittest

from file_identity import experiment
from identity_review import audit


class FileIdentity(unittest.TestCase):
    def test_real_reopen_and_shifted_challenges(self):
        report = dict(experiment(),commit="dev",run="local")
        result = audit(report,"dev","local")
        self.assertEqual(result["decisions"],"reject")
        paths = [(("release",),True),(("challenges",1,"held","links"),0),
                 (("development",1,"consumer","original"),True),
                 (("challenges",2,"seed"),report["challenges"][1]["seed"]),
                 (("proposals","object","shifted","false_accept"),0),
                 (("challenges",-1,"final_held","links"),1)]
        for path,value in paths:
            edited = deepcopy(report)
            entry = edited
            for key in path[:-1]:
                entry = entry[key]
            entry[path[-1]]=value
            with self.subTest(path=path),self.assertRaises(ValueError):
                audit(edited,"dev","local")
