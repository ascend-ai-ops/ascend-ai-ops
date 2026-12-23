import hashlib
import json
from pathlib import Path
import unittest
from matrix_compare import compare

SHA="0d2a239342ee1fe48e9542cfbfcd1c41bbca3175"
DIGESTS={'normal': '9103e500012dcd36d96706117eb008619a4f40636c17d9f03114cc4b2b8165c9', 'defer': 'be069cea8b7560985f1545bfcb20a9bc2a11d44a12432f3e9d43572e91cfc724'}


def archive(mode):
    raw=Path(__file__).with_name("examples").joinpath(f"matrix-51198220724-{mode}.json").read_bytes()
    if hashlib.sha256(raw).hexdigest()!=DIGESTS[mode]:
        raise ValueError("changed archive")
    return json.loads(raw)


class CollectionTest(unittest.TestCase):
    def test_stall(self):
        a,b=compare(archive("normal"),archive("defer"),SHA)
        self.assertEqual(a["stalls"][0]["gc_overlap"],159585342)
        self.assertEqual(b["stalls"],[])
        self.assertEqual(b["timely"]-a["timely"],592)
        self.assertGreater(b["first_to_last_start_ns"],a["first_to_last_start_ns"])

    def test_invalid(self):
        for case in ("collection","start","mode","weight"):
            with self.subTest(case=case),self.assertRaises(ValueError):
                a,b=archive("normal"),archive("defer")
                if case=="collection":
                    b["gc_events"].pop()
                if case=="start":
                    a["runs"][1]["start"]=a["runs"][0]["start"]
                if case=="mode":
                    b["gc_mode"]="normal"
                if case=="weight":
                    b["runs"][0]["initial"]="other"
                compare(a,b,SHA)
