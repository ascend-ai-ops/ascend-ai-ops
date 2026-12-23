from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import unittest

from journey_review import audit as audit_order
from recovery_review import audit, selection


def archive(name,digest):
    raw = Path(__file__).with_name("examples").joinpath(name).read_bytes()
    if sha256(raw).hexdigest()!=digest:
        raise ValueError("changed record")
    return raw


class Candidate(unittest.TestCase):
    def test_failed_transfer_only_proves_source(self):
        raw = archive("journey-51320460955.json","07d38c77c38e1d10954b94f316d7ca5ecadafc0ac8c4d61684f986e1db3779fa")
        order = json.loads(raw)
        source = audit_order(order,"561a821459cdb1d8b2eb82119e36fb9303320e9e","51320460955")
        self.assertEqual(source["verified_after_retry"],3)
        self.assertEqual(order["replay_cpu"]["mkl"],"COMPATIBLE")
        self.assertNotIn("calibration",order["replay_cpu"])
        self.assertFalse(source["release"])


COMMIT = "02e4ac1c08007b6be5d1ef0bb2caf48713c09b22"
RUN = "51321754395"
EVIDENCE = [
    ("journey-51321754395.json","5d72c004d0f47530f64546f3bd6e2e20d47e357345c9157ad4477a8848147d3b"),
    ("replacement-51321754395.json","1566fbafaccce6ba09e146d4a48a06a34c204872ea79f338909fd509795c4249"),
    ("candidate-1-51321754395.json","4cfa4d39adccc37c0ead21084a552f42035bdaa77b9cde04d47a1c99a979c0c1"),
    ("candidate-2-51321754395.json","1fb0242d231a63794ab87d2c1f69729eba257c7422a455ca052ae1eafda7ac37"),
]


class Transfer(unittest.TestCase):
    def setUp(self):
        self.raw = archive(*EVIDENCE[0])
        self.report,*self.sites = [json.loads(archive(*item)) for item in EVIDENCE[1:]]
        self.origin = self.report["origin"]
        self.anchor = sha256(self.raw).hexdigest()

    def inspect(self,report):
        return audit(self.raw,report,COMMIT,RUN,self.anchor,self.origin,self.sites)

    def test_actual_transfer(self):
        result = self.inspect(self.report)
        self.assertEqual(result,dict(sites_screened=len(self.sites),blocked_rollback=1,replicas=2,
                         revocations=2,computed_batches=2,rejected=8,accepted_batches=1,
                         checkpoints=3,release=False))

    def test_reject_changed_observations_and_replayed_result(self):
        trail = self.report["trail"]
        for path,value in [
                (("origin",),self.report["site"]),
                (("anchor",),"0"*64),
                (("trail",2,"status"),"claimed"),
                (("trail",5,"mounted"),trail[3]["ticket"]["volume"]),
                (("trail",8,"status"),"verified"),
                (("trail",11,"instance"),trail[12]["instance"]),
                (("trail",13,"result"),trail[14]["result"]),
                (("trail",15,"status"),"verified"),
                (("rollback","snapshot"),self.report["rollback"]["confirmed"]),
                (("rollback","rejected"),"closed"),
                (("outputs",1,"answer","challenge"),trail[3]["ticket"]["challenge"]),
                (("outputs",0,"answer","proofs",2,"next_state","adam"),False),
                (("outputs",1,"end"),trail[14]["at"]),
                (("release",),True)]:
            with self.subTest(change=path):
                bad = deepcopy(self.report)
                cur = bad
                for k in path[:-1]:
                    cur = cur[k]
                cur[path[-1]] = value
                with self.assertRaises(ValueError):
                    self.inspect(bad)

    def test_screening_cannot_skip_exact_match(self):
        # Inject a mismatch at step four only. Earlier scores remain intact.
        source = json.loads(self.raw)
        fallback = dict(self.sites[-1],slot=2)
        first = deepcopy(fallback)
        first.update(site="1"*64,slot=1,eligible=False)
        with self.assertRaises(ValueError):
            selection(source,self.report,[first,fallback])
        first["cpu"]["calibration"][3]["adam"]="0"*64
        selection(source,self.report,[first,fallback])
        first["eligible"] = True
        with self.assertRaises(ValueError):
            selection(source,self.report,[first,fallback])
        with self.assertRaises(ValueError):
            selection(source,self.report,[])
