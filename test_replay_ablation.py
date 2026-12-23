from copy import deepcopy
import json
from hashlib import sha256
from pathlib import Path
import unittest

from journey_review import audit
from replay_ablation import compare


def load(file,expected):
    raw = Path(__file__).with_name("examples").joinpath(file).read_bytes()
    if sha256(raw).hexdigest()!=expected:
        raise ValueError("unrecognized experiment")
    return json.loads(raw)


class Arithmetic(unittest.TestCase):
    def test_native_score_collision(self):
        samples = []
        for run,sha,checksum in [
            ("51317434889","11e323737e32b1fd5eac6ababcd3e1952f6e33f7",
             "b16353bd5f3d5efee8c06daed1a8bcc1c2ea353f7fed3450a7be22129c959b75"),
            ("51319302616","c368dfa779a8a7236f9fac55fafeb83be8c90a3d",
             "d82ee4556c80012bb304c8885dab108b8da574fbe2df7800e76a10df9dac7ca7")]:
            record = load("journey-"+run+".json",checksum)
            audit(record,sha,run)
            samples.append(record["proofs"])
        for left,right in zip(*samples):
            a,b = left["reference"],right["reference"]
            self.assertNotEqual(a["digest"],b["digest"])
            self.assertEqual({k:v for k,v in a.items() if k!="digest"},
                             {k:v for k,v in b.items() if k!="digest"})

    def test_attention_path_on_arm(self):
        run = load("replay-arm64.json","dc42c53a251bea4e41282d7d247fca673041ba5d5d84ef32dd29ee5717d13db1")
        rows = run["rows"]
        result = compare(rows)
        self.assertEqual(result,run["differences"])
        self.assertEqual(rows[0]["arch"],"arm64")
        self.assertEqual(rows[0]["torch"],"2.7.1")
        self.assertFalse(run["release"])
        self.assertEqual(rows[3]["steps"],rows[4]["steps"])
        for mode in ("no_mkldnn","no_mha_fastpath"):
            self.assertFalse(any(result[mode].values()))
        self.assertEqual(result["math_sdp"],dict(digest=3,adam=3,rng=0,exact_matches=0,
                         expected_reward=1,same_scores_different_state=2))
        edited = deepcopy(rows)
        edited[4]["steps"][1]["adam"] = "0"*64
        with self.assertRaisesRegex(ValueError,"repeat"):
            compare(edited)
