"""Second independent draw and separate calibration oracle."""
import hashlib
import json
from pathlib import Path
import unittest
from checkpoint_review import audit
from method_review import compare
from test_held_archive import read as first

RUN="51267989396"
SHA="771b9cd0d632ece5eb5a4cd9b3b36497b1609e28"
DIGESTS={'seal': '72494f30df2c9f9f68db2059c0b61bab2af30972af57060a3f12f0c4b02582f5', 'held-a': '535fabfbc7a346881d18de151af57575b374ba02ab0ffe218c2cb4581b85954a', 'held-b': 'b79303f4e604b2ca302236d5ac725e4058bae44c6e20ee0666e5f87b94ee8443', 'checkpoint': 'c0d66c2c984d0a739506a2c2b65fb11328c7eb59e0828e58c15b8255dcb944d2'}


def read(key):
    raw=Path(__file__).with_name("examples").joinpath(f"{key}-{RUN}.json").read_bytes()
    if hashlib.sha256(raw).hexdigest()!=DIGESTS[key]:
        raise ValueError("archive changed")
    return json.loads(raw)


class CrossDomainArchive(unittest.TestCase):
    def test_new_draw(self):
        self.assertEqual(read("seal"),first("seal"))
        self.assertEqual(len({reader(key)["seed"] for reader in (read,first)
                              for key in ("held-a","held-b")}),4)
        data=compare([read("held-a"),read("held-b")],read("seal"),SHA,RUN)
        self.assertEqual([r["wins"] for r in data["totals"].values()],[12,10])
        self.assertEqual([r["rollback"] for r in data["totals"].values()],["S0","S0"])
        self.assertFalse(data["release"])

    def test_checkpoint(self):
        rows=read("checkpoint")
        self.assertEqual([r["false_accept"] for r in audit(rows,SHA)],[10,3,0])
        rows["held"][0]["payload"]="{}"
        with self.assertRaises((KeyError,ValueError)):
            audit(rows,SHA)

    def test_read_only_inventory(self):
        path=Path(__file__).with_name("examples")/"site-probe-51269180013.json"
        site=json.loads(path.read_bytes())
        self.assertEqual(site["commit"],"a3cd7f266ea056a075a3dc87efba2dca99dfe8d3")
        self.assertEqual(site["root_type"],"overlay")
        self.assertEqual(sum(site["block_inventory"].values()),9)
        self.assertFalse(site["root_block_link"])
        self.assertEqual((site["mapping"],site["mode"]),("unverified","hold"))
        self.assertIs(site["write_allowed"],False)
