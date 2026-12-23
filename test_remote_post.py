from contextlib import chdir
from copy import deepcopy
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from unittest import TestCase
from unittest.mock import patch

from cut_evidence import ARCHIVE
from remote_post import client,get,put,recipient,STEPS


def loopback():
    data = json.loads(ARCHIVE.read_bytes())
    run,attempt = data["key"].split("-")
    with patch.object(sys,"path",[str(Path(__file__).resolve().parent)]+sys.path),TemporaryDirectory() as folder,chdir(folder),patch.dict(os.environ,GITHUB_SHA=data["rev"],
            GITHUB_RUN_ID=run,GITHUB_RUN_ATTEMPT=attempt):
        put("order.json",data["packet"]["order"])
        thread = Thread(target=client,args=("1"*64,),daemon=True)
        thread.start()
        for step in STEPS[1::2]:
            recipient(step,"2"*64)
        thread.join(10)
        assert not thread.is_alive()
        return get("order"),{s:get(s) for s in STEPS},data["rev"],data["key"]

from remote_post_review import audit


class Exchange(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.order,cls.msg,cls.rev,cls.key = loopback()

    def review(self,msg,reviewer="3"*64):
        return audit(self.order,msg,self.rev,self.key,reviewer)

    def test_restored_four_files(self):
        result = self.review(self.msg)
        self.assertEqual(result["hosts"],4)
        self.assertEqual(result["cases"]["acked"]["additional"],0)
        self.assertEqual(result["cases"]["before"]["additional"],1)
        self.assertEqual(result["cases"]["lost"]["positive_returned"],0)

    def test_reject_wrong_receipts_even_with_matching_net(self):
        data = deepcopy(self.msg)
        data["creditable"]["body"]["acked"]["correction"]["receipt"]["delta"] = 1
        self.assertRaisesRegex(ValueError,"positive receipts",self.review,data)
        data = deepcopy(self.msg)
        data["settled"]["body"]["lost"]["late"] = "inserted"
        self.assertRaisesRegex(ValueError,"invalid settled",self.review,data)

    def test_reject_writer_reuse_and_missing_approval(self):
        self.assertRaises(ValueError,self.review,self.msg,"1"*64)
        data = deepcopy(self.msg)
        data["take"]["body"]["before"]["approval"]["exit_observed"] = False
        self.assertRaisesRegex(ValueError,"invalid take",self.review,data)

    def test_four_runner_archive(self):
        from remote_evidence import replay
        result = replay()
        self.assertEqual(result["cases"]["acked"]["positive_returned"],1)
        self.assertFalse(result["release"])
