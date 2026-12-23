import json
from pathlib import Path
import unittest

from path_replay import ARCHIVE, REVISION, recorded
from path_review import review


class PathArchive(unittest.TestCase):
    def test_observations(self):
        self.assertEqual([r for _,r in recorded()],["east","east","west"]+[None]*6+["east","east"])

    def test_contested(self):
        raw = Path(__file__).with_name("examples").joinpath(ARCHIVE).read_bytes()
        for key in ("permission","capacity","clock","observation","source"):
            with self.subTest(case=key),self.assertRaises(ValueError):
                data=json.loads(raw)
                rows=data["events"]
                if key=="permission":
                    rows[0]["decision"]["apply"]=True
                if key=="capacity":
                    rows[2]["decision"]["streams"]=3
                if key=="clock":
                    rows[-1]["time_ns"]+=6_000_000_000
                if key=="observation":
                    rows[6]["rows"]=rows[1]["rows"]
                if key=="source":
                    data["commit"]="other"
                review(data,REVISION)
