from hashlib import sha256
import json
from pathlib import Path
import unittest

from link_held_review import audit

RUN = "51285149634"
SHA = "ef55191568cafd124f607352848c214753de883b"
HASHES = {"link-seal":"01ece97c30b1633700683d2591dba998c314ea2de62988619256a4f8a2244277","held-link-a":"e33541e0b1f398f4fb2658cdd4ce0c719fee4d0b8514fff350b3f3f88cd4d345",
          "held-link-b":"75c39e8feba4791a94bc31ce11882b1b5f6cbcc5de38751616a2bdccd430aace"}


def evidence():
    raw = {}
    for name,checksum in HASHES.items():
        data = Path(__file__).with_name("examples").joinpath(f"{name}-{RUN}.json").read_bytes()
        if sha256(data).hexdigest()!=checksum:
            raise ValueError("held evidence changed")
        raw[name] = data
    return raw["link-seal"],{k:json.loads(raw["held-link-"+k]) for k in "ab"}


class HeldMethods(unittest.TestCase):
    def test_scope(self):
        plan,records = evidence()
        report = audit(plan,records,SHA,RUN)
        self.assertFalse(report["release"])
        for tag in "ab":
            self.assertEqual(len(report["results"][tag]),6)
            for stats in report["results"][tag].values():
                self.assertEqual(stats["alarm_total"],62)
                self.assertEqual(stats["charged"],2)

    def test_unmatched(self):
        for fault in ("runner","order","seed","rate","selection","event","counter","promotion","goal","seal"):
            with self.subTest(fault=fault),self.assertRaises(ValueError):
                raw,samples = evidence()
                b=samples["b"]
                row=b["trials"][0]
                if fault=="runner":
                    b["sample"]="a"
                if fault=="order":
                    b["trials"].reverse()
                if fault=="seed":
                    b["seed"]=samples["a"]["seed"]
                if fault=="rate":
                    row["events"][1]["scenario"][2]+=1
                if fault=="selection":
                    row["mode"]="separate"
                if fault=="event":
                    row["events"][0]["link"]["alarms"].pop()
                if fault=="counter":
                    row["events"][1]["link"]["alarms"][1][3][3]+=1
                if fault=="promotion":
                    b["release"]=True
                if fault=="goal":
                    raw=json.dumps(dict(json.loads(raw),study_target_ms=300)).encode()
                if fault=="seal":
                    b["proposal"]="0"*64
                audit(raw,samples,SHA,RUN)

    def test_margin_revision(self):
        from margin_plan import seal
        from margin_review import verify
        raw=seal("dev","test")
        verify(raw,"dev","test")
        self.assertEqual(raw["rule"]["margin_ms"],30)
        for change in (dict(study_ms=250),dict(candidate="feedback"),dict(extra_lane=True),
                       dict(rule=dict(raw["rule"],margin_ms=25))):
            with self.assertRaises(ValueError):
                verify(dict(raw,**change),"dev","test")
