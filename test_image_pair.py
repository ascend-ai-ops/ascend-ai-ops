from copy import deepcopy
import json
import unittest

from image_review import audit
from test_recovery_site import archive

RECIPE = "b41de326ef0bef645c0122333c9f91db6719c8079722fb4f1eb2ec27f4238190"
COMMIT = "9314840a8e895068904f369a351c70288cac4e60"
RUN = "51324798033"


def records():
    return [json.loads(archive("image-"+name+"-"+RUN+".json",digest)) for name,digest in (
        ("trainer","466f24e1e5bf7a73e31bd7f9bde815bb6092ef4794cf51346859ffba67a24964"),
        ("reader","c36ca035e80896d46b1d59ede24cf513c400670809b37efd15d4a86bf27f6c67"))]


class ImageTrial(unittest.TestCase):
    def test_two_orders(self):
        out = audit(records(),COMMIT,RUN,RECIPE)
        self.assertEqual(out["checkpoints"],6)
        self.assertTrue(out["eligible_for_trial"])
        self.assertFalse(out["release"])
        for row in out["pairs"]:
            self.assertEqual((row["bytes_saved"],row["removed_packages"]),(232439838,15))
            self.assertLess(row["build_ns"]["reader"],row["build_ns"]["trainer"])

    def test_equivalence_before_savings(self):
        for fault in ("present","after","clock","order","base"):
            r = records()
            small = r[0]["builds"][1]
            if fault=="present":
                small["checks"]["ray"]="2.56.0"
            elif fault=="after":
                small["checks"]["result"]["proofs"][-1]["next_state"]["rng"]=False
            elif fault=="clock":
                small["end"]=small["begin"]
            elif fault=="order":
                r[1]=deepcopy(r[0])
            else:
                r[1]["base"]="sha256:"+"0"*64
            with self.subTest(fault=fault),self.assertRaises(ValueError):
                audit(r,COMMIT,RUN,RECIPE)

    def test_mixed_cost_does_not_advance(self):
        r = records()
        r[0]["builds"][1]["size"]=r[0]["builds"][0]["size"]
        self.assertFalse(audit(r,COMMIT,RUN,RECIPE)["eligible_for_trial"])
