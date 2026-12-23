"""Re-evaluate archived workload draws against the frozen development choice."""
import hashlib
import json
from pathlib import Path
import unittest
from method_review import compare
from holdout_review import audit

RUN="51266711447"
SHA="83c4a3bb40033886dee2bdbbd9e10f7cd8bef9e1"
DIGESTS={'seal': '72494f30df2c9f9f68db2059c0b61bab2af30972af57060a3f12f0c4b02582f5', 'held-a': 'a52e0e73a414d98fe33827c45525c017f145c85f60b7faca066d6730ead5cb05', 'held-b': 'e0e3d810ac41818018cb8f0db4f4ccaeeb6d4a22a8eac767e7d3b0010dfe27d0'}

def read(key):
    raw=Path(__file__).with_name("examples").joinpath(f"{key}-{RUN}.json").read_bytes()
    if hashlib.sha256(raw).hexdigest()!=DIGESTS[key]:
        raise ValueError("archive changed")
    return json.loads(raw)


class HoldoutArchive(unittest.TestCase):
    def test_samples(self):
        a,b=read("held-a"),read("held-b")
        result=compare([a,b],read("seal"),SHA,RUN)
        self.assertEqual([r["total"] for r in result["totals"].values()],[24,24])
        self.assertFalse(result["release"])
        with self.assertRaises(ValueError):
            compare([a,a],read("seal"),SHA,RUN)

    def test_reject(self):
        for case in ("goal","cost","reorder","quota","quality","checkpoint","arrival","release"):
            with self.subTest(case=case),self.assertRaises(ValueError):
                data=read("held-a")
                t=data["runs"][0]
                d=t["receipt"]
                r=d["runs"][0]
                if case=="goal":
                    data["plan"]["goal"]="G0"
                if case=="cost":
                    t["elapsed"]=1
                if case=="reorder":
                    data["runs"].reverse()
                if case=="quota":
                    d["quota"]="max 10000"
                if case=="quality":
                    r["records"][0][3][0][0]=8
                if case=="checkpoint":
                    r["initial"]="other"
                if case=="arrival":
                    r["records"][0][0]+=1
                if case=="release":
                    data["release"]=True
                audit(data,SHA,RUN)
