from contextlib import closing
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from checkpoint_client import verified_copy
from delivery_book import initialize, existing, expect, save, recover
from receipt_questions import conflicts, digest, source, study


class ReceiptQuestions(unittest.TestCase):
    def test_repeat_order(self):
        from journey_review import audit
        raw = Path(__file__).with_name("examples").joinpath("journey-51317434889.json").read_bytes()
        self.assertEqual(digest(raw),"b16353bd5f3d5efee8c06daed1a8bcc1c2ea353f7fed3450a7be22129c959b75")
        data = json.loads(raw)
        result = audit(data,"11e323737e32b1fd5eac6ababcd3e1952f6e33f7","51317434889")
        self.assertEqual((result["verified_before_retry"],result["verified_after_retry"]),(2,3))
        self.assertFalse(result["release"])
        self.assertEqual(conflicts(data["journey"]),conflicts(source()))

    def test_match_requires_same_authority_and_path(self):
        flow = source()
        self.assertEqual([r["windows"] for r in conflicts(flow)],[[3,4]])
        flow["budget"]["decisions"][3]["epoch"] += 1
        self.assertEqual(conflicts(flow),[])
        flow = source()
        flow["endpoints"][1]["logs"]["west"]["trace"] = [
            x for x in flow["endpoints"][1]["logs"]["west"]["trace"]
            if x[:2]!=[5,"duplicate"]]
        self.assertEqual(conflicts(flow),[])

    def test_real_client_exits_and_consumer_label(self):
        result = study()
        held = result["challenge"]
        self.assertEqual(len(result["development"]),3)
        self.assertEqual(len(held),7)
        for row in result["development"]+held:
            self.assertEqual(row["exit"],-9)
            self.assertTrue(row["observations"]["used"])
            self.assertEqual(row["observations"]["ack"],row["cut"]=="after_reply")
            self.assertEqual(row["resumed"],row["cut"]!="before_save" and row["change"]=="none")
            self.assertEqual(row["exported"],row["resumed"])
        self.assertEqual(result["result"],dict(append_only=None,candidate=["used","readback"],
            baseline=dict(false_accept=2,false_reject=1),changed=dict(false_accept=2,false_reject=0),
            at_export=dict(false_accept=0,false_reject=0),unresolved=[[1,4],[2,6]],release=False))
        print("receipt-study",json.dumps(result["result"],sort_keys=True),flush=True)

    def test_export_is_bound_to_subject_and_immutable_bytes(self):
        with TemporaryDirectory() as home:
            client = Path(home)/"orders"
            initialize(client,Path(home)/"invoice")
            expect(client,1,"first",digest(b"abc"),3)
            save(client,1,"first",b"abc")
            order = recover(client)[0]
            with closing(existing(client)) as db:
                for change in (dict(tracking="other"),dict(seq=2),dict(expected="x"),dict(size=0)):
                    with self.assertRaises(ValueError):
                        verified_copy(db,dict(order,**change))
                body = verified_copy(db,order)
                with db:
                    db.execute("UPDATE copies SET body=?",(b"xyz",))
                self.assertEqual(body,b"abc")
                with self.assertRaisesRegex(ValueError,"changed"):
                    verified_copy(db,order)
