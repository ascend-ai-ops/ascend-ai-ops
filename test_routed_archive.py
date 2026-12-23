from hashlib import sha256
import json
from pathlib import Path
import unittest

from route_review import audit
from shard_review import audit as transfers

REVISION = "3a4435573374452bfb8e57c48d747343b41d21a4"
HASHES = {"routed":"9bad0d2e2b155d90c8fdfcd060cdc3880b6b826ef37362c07b7bbdeb950f85a4", "shards":"291194ddcfb925e804373db70aab18bb5f3c43a416d81f90b88b3165fb2d08da"}


def load(name):
    raw = Path(__file__).with_name("examples").joinpath(f"{name}-51276807463.json").read_bytes()
    if sha256(raw).hexdigest() != HASHES[name]:
        raise ValueError("training record changed")
    return json.loads(raw)


class RouteArchive(unittest.TestCase):
    def test_training(self):
        self.assertEqual(audit(load("routed"), REVISION),
                         dict(prepared=4,effective=2,discarded=2,stale_retries=2,release=False))
        self.assertEqual(transfers(load("shards"), REVISION)["effective"],6)

    def test_inconsistent(self):
        for case in ("lease","restore","commit","retry","source","count","release"):
            with self.subTest(case=case),self.assertRaises(ValueError):
                d=load("routed")
                if case=="lease":
                    d["leases"].pop()
                if case=="restore":
                    d["restored"]["expected_reward"]=0
                if case=="commit":
                    d["events"][2][2]="committed"
                if case=="retry":
                    d["retries"][1]="committed"
                if case=="source":
                    d["archive"]="0"*64
                if case=="count":
                    d["events"][5][-1]+=1
                if case=="release":
                    d["release"]=True
                audit(d,REVISION)
