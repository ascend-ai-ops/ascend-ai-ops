from hashlib import sha256
import json
from pathlib import Path
import unittest

from handoff_metrics import CONFIRMED_FIELDS,snapshot
from handoff_panel_review import verify


class ProofWatch(unittest.TestCase):
    def test_archived_dashboard(self):
        root = Path(__file__).parent
        board = json.loads((root/"observability/delivery-proof.json").read_bytes())
        self.assertEqual(len(board["panels"]),12)
        for i,panel in enumerate(board["panels"],1):
            self.assertEqual(panel["id"],i)
            self.assertEqual(panel["targets"][0]["expr"],
                             'ascend_handoff_events{job="handoff",kind="'+CONFIRMED_FIELDS[i-1]+'"}')
        raw = (root/"examples/proof-watch-51385129963.json").read_bytes()
        self.assertEqual(sha256(raw).hexdigest(),"56573ebe11deb9e84e9018b028e4a29f21fd9dbfdf1c57cf0253a15898d58c1a")
        data = json.loads(raw)
        self.assertEqual((data["run"],data["commit"]),("51385129963","3cb208c9daf12e994a3b86df158613282613bfb0"))
        trace = data["trace"]
        baseline = snapshot(True)
        self.assertEqual(verify(trace,baseline),[144,143,144,144,0,144])
        trace[3]["alerts"] = []
        with self.assertRaisesRegex(ValueError,"observation or alert"):
            verify(trace,baseline)
