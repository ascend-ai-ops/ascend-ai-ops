from copy import deepcopy
from hashlib import sha256
import json
import unittest

from recovery_review import audit
from screening_review import study
from site_cost import audit as costs
from test_recovery_site import archive, EVIDENCE as PRIOR, RUN as OLD_RUN, COMMIT as OLD_COMMIT

COMMIT = "36f2c0853e145bf451c559c4986896c073d25945"
RUN = "51324507301"
EVIDENCE = [
    ("journey-51324507301.json","f951938ed021ec61f26816dd75fdf6c0cdcfd6ad43af36d450421435e47615d8"),
    ("replacement-51324507301.json","c89d26471376f5f4c88fa5ad4f03cbf61bad804105793593dee2e88a3b6c16c2"),
    ("candidate-1-51324507301.json","f9228e92d213eff5b814538eb4b76019edad3b414ec69e633ff697b4a4a96cce"),
    ("candidate-2-51324507301.json","4be4265286a4be26b2ce8140b8789f8edb6484f272b6a4a12c101ca14438b0b0"),
    ("candidate-3-51324507301.json","0a5ff6fa1a15fc54e51eaadbf7dc3ae7f4ef8a185cac485af6aa8c6c11ccaa7f"),
    ("cost-51324507301.json","54597ca08f007a7e54b4fffbb4f6da079edff6ee76776775a5464d432c0bb920"),
    ("cost-51321754395.json","c7bb88598b9203576955e362a9a1bbd3ab4c122f5039c8815fb846c57ea0b177"),
]


class ScreenArchive(unittest.TestCase):
    def setUp(self):
        self.raw = archive(*EVIDENCE[0])
        self.report,*self.sites,self.current,self.before = [json.loads(archive(*item)) for item in EVIDENCE[1:]]

    def test_controlled_and_live_results(self):
        out = audit(self.raw,self.report,COMMIT,RUN,sha256(self.raw).hexdigest(),self.report["origin"],self.sites)
        result = out["study"]
        self.assertEqual(result["false_accept"],dict(first=8,edges=4,full=0,prefix=0))
        self.assertEqual([result["costs"][key]["updates"] for key in ("full","prefix")],[48,36])
        self.assertEqual((out["checkpoints"],out["accepted_batches"],out["release"]),(3,1,False))
        self.assertEqual(out["probes"][-1]["updates"],4)
        self.assertIsNone(out["probes"][-1]["first_mismatch"])

    def test_costs_and_download_conditions(self):
        old = [json.loads(archive(*p)) for p in PRIOR[2:]]
        old_jobs = costs(self.before,OLD_COMMIT,OLD_RUN,old)["sites"]
        self.assertEqual([sum(j[k] for j in old_jobs) for k in ("wall_s","build_s","select_s")],[123,79,6])
        new_jobs = costs(self.current,COMMIT,RUN,self.sites)["sites"]
        self.assertEqual([j["downloaded"] for j in new_jobs],[False]*(len(self.sites)-1)+[True])
        order = [j for j in self.before["jobs"] if j["name"]=="site1 / candidate"][0]
        next(s for s in order["steps"] if s["number"]==8)["conclusion"]="success"
        with self.assertRaises(ValueError):
            costs(self.before,OLD_COMMIT,OLD_RUN,old)

    def test_cannot_cut_evidence_to_claim_savings(self):
        source = json.loads(self.raw)
        rows = source["replay_cpu"]["calibration"]
        for defect in ("short","completed","clock","fault","order","extra","authority"):
            record = deepcopy(source["screening"])
            rng = record["pairs"][2]
            control = rng["runs"]["full"]
            checked = rng["runs"]["prefix"]
            if defect=="short":
                checked["rows"].pop()
            elif defect=="completed":
                checked["rows"].extend(control["rows"][2:])
            elif defect=="clock":
                checked["elapsed"][-1][1]=1
            elif defect=="fault":
                control["rows"][1]["rng"]=rows[1]["rng"]
            elif defect=="order":
                rng["order"].reverse()
            elif defect=="extra":
                record["pairs"].pop()
            else:
                record["release"]=True
            with self.subTest(defect=defect),self.assertRaises(ValueError):
                study(rows,record)
