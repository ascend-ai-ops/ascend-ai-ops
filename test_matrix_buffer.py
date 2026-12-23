"""Replay all 48 windows including both controls, with no model dependencies."""
import hashlib
import json
from pathlib import Path
import unittest
from matrix_compare import compare

SHA="2f24b41f18221e0af9c5693dfa73a1beb81566b5"
DIGESTS={'normal': '556f4c569af1a026050d7b8cc7301efeba424634d6ca116b0a37f2861893fe22', 'defer': 'c0d697e2cba8d64d04cf8ad1c975369169ff543e8a3c9a19d66fa5c27c1b255d', 'buffer': 'ddc4fa49a3a63a278b30940be6362eeba4b7b3c7d69f2474c576580e48f8406a'}


def read(mode):
    raw=Path(__file__).with_name("examples").joinpath(f"matrix-51204078595-{mode}.json").read_bytes()
    if hashlib.sha256(raw).hexdigest()!=DIGESTS[mode]:
        raise ValueError("altered run")
    return json.loads(raw)


class BufferTest(unittest.TestCase):
    def test_collection_cost(self):
        baseline=read("normal")
        for mode,steps,span in [("defer",2012,31743823746),("buffer",1989,30761651135)]:
            base,alt=compare(baseline,read(mode),SHA,mode)
            self.assertEqual((base["timely"],base["steps"]),(53216,2015))
            self.assertEqual(base["stalls"][0]["gc_overlap"],154315453)
            self.assertEqual((alt["timely"],alt["steps"]),(53760,steps))
            self.assertEqual(alt["first_to_last_start_ns"],span)
            self.assertEqual(alt["stalls"],[])
            self.assertEqual(alt["decisions"],dict(decoder="repeat",joint="repeat"))
