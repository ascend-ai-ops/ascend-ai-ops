from hashlib import sha256
import json
from pathlib import Path
import unittest

from repeat_review import review
from shard_review import audit

REVISION = "bea901bdd41f054634e7831b2e9915a57620f65d"
HASHES = {"repeat":"b06407f7c0bb0faf0bb7a7e845b7e89af97740c4c96f9799a380861ca9f51418","shards":"ec955d611718348d520801ad93c92cd85323024ced5c1e90ef9a4ce4330cfe4b"}


def load(name):
    raw = Path(__file__).with_name("examples").joinpath(f"{name}-51278163452.json").read_bytes()
    if sha256(raw).hexdigest()!=HASHES[name]:
        raise ValueError("modified evidence")
    return json.loads(raw)


class DispatchTests(unittest.TestCase):
    def test_native(self):
        recovery = load("shards")
        self.assertEqual(audit(recovery,REVISION)["effective"],6)
        diff = review(load("repeat"),recovery,REVISION)
        self.assertEqual(diff["repeat"]["changed"],0)
        self.assertIsNone(diff["repeat"]["first_difference"])

    def test_inconsistent(self):
        for case in ("first","missing","threads","last","repeat","nan","source"):
            with self.subTest(case=case),self.assertRaises(ValueError):
                d = load("repeat")
                trials = d["trials"]
                if case=="first":
                    trials["aten"]["stages"][0]="0"*64
                if case=="missing":
                    del trials["mkl"]
                if case=="threads":
                    trials["both"]["threads"]=4
                if case=="last":
                    trials["aten"]["stages"][-1]="f"*64
                if case=="repeat":
                    trials["repeat"]["changed"]=1
                if case=="nan":
                    trials["mkl"]["max_abs"]=float("nan")
                if case=="source":
                    d["commit"]="other"
                review(d,load("shards"),REVISION)
