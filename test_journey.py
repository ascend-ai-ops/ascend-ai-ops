from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from journey_ledger import initialize, close_stage, request_review, binding, consistent
from journey_review import copies

EXAMPLES = Path(__file__).with_name("examples")


class Billing(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.path = Path(root.name)/"invoice"
        d = json.loads((EXAMPLES/"checkpoint-51310257176.json").read_bytes())
        self.proofs = d["proofs"]
        self.lines = []
        for row,p in zip([r for r in d["records"] if r[7]=="live"],self.proofs):
            event, = [e for e in d["receiver"]["events"] if e["event"]=="charge-"+row[0]]
            self.lines.append(dict(event,size=p["size"]))
        self.orders = copies(self.lines,3)
        initialize(self.path,self.lines)
        self.sign_fixture(1)

    def sign_fixture(self,n):
        challenge = request_review(self.path,n)
        for p,line in zip(self.proofs,self.lines):
            p["binding"] = binding(line,challenge)

    def close(self,n):
        return close_stage(self.path,self.lines,n,self.orders,self.proofs)["books"]

    def test_order_and_proof_binding(self):
        self.orders[1]["stored"]["tracking"] = self.orders[0]["tracking"]
        self.proofs[-1]["fields"]["rng"] = False
        r = self.close(1)
        self.assertEqual(len(r["published"]["posted"]),3)
        self.assertEqual(r["verified"]["posted"],[self.lines[0]["event"]])
        self.assertEqual(self.close(1)["verified"]["added"],[])
        self.proofs[-1]["fields"]["rng"] = True
        with self.assertRaises(ValueError):
            self.close(1)
        self.sign_fixture(2)
        self.assertEqual(self.close(2)["verified"]["added"],[self.lines[-1]["event"]])
        with self.assertRaises(ValueError):
            self.close(1)

    def test_concurrent_replay_and_late_dispute(self):
        with ThreadPoolExecutor(2) as pool:
            passes = list(pool.map(self.close,[1,1]))
        for mode in ("verified","published"):
            self.assertEqual(sorted(len(p[mode]["added"]) for p in passes),[0,3])
        self.proofs[0]["next_state"]["adam"] = False
        self.sign_fixture(2)
        r = self.close(2)["verified"]
        self.assertEqual(r["disputed"],[self.lines[0]["event"]])
        self.assertEqual(len(r["posted"]),3)

    def test_mixed_orders_and_gaps(self):
        with self.assertRaises(ValueError):
            self.close(2)
        self.lines[0]["tenant"] = "red"
        with self.assertRaises(ValueError):
            self.close(1)
        self.lines[0]["tenant"] = "blue"
        self.proofs[2] = deepcopy(self.proofs[1])
        with self.assertRaises(ValueError):
            self.close(1)

    def test_identical_files_do_not_identify_the_order(self):
        old = json.loads((EXAMPLES/"fork-51300143809.json").read_bytes())
        self.assertNotEqual(old["run"],self.lines[0]["run"])
        self.assertTrue(all(consistent(line,copy,p) for line,copy,p in
                            zip(self.lines,self.orders,old["proofs"])))
        with self.assertRaisesRegex(ValueError,"unbound"):
            close_stage(self.path,self.lines,1,self.orders,old["proofs"])
        for key in ("run","order","tenant","lease_id","event","digest","storage","compute","challenge"):
            swapped = deepcopy(self.proofs)
            swapped[2]["binding"][key] = "foreign"
            with self.assertRaisesRegex(ValueError,"foreign"):
                close_stage(self.path,self.lines,1,self.orders,swapped)
        self.close(1)
        self.assertNotEqual(request_review(self.path,2),self.proofs[0]["binding"]["challenge"])
        with self.assertRaisesRegex(ValueError,"replayed"):
            self.close(2)
        self.sign_fixture(2)
        self.assertEqual(self.close(2)["verified"]["added"],[])


class IntegratedReceipt(unittest.TestCase):
    def test_timing_heuristic(self):
        from journey_questions import study
        result = study()
        self.assertEqual(result["candidate"],["score","next_model","next_version","next_adam","load_rng"])
        self.assertEqual(result["calibration_pairs"],2)
        self.assertEqual(result["baseline"],dict(false_accept=1,false_reject=0))
        self.assertEqual(result["changed"],dict(false_accept=0,false_reject=0))
        self.assertFalse(result["release"])

    def test_reject_mixed_evidence(self):
        from journey_questions import independent
        from journey_review import audit
        original = independent()
        def check(d):
            return audit(d,original["commit"],original["run"])
        proof = check(original)
        self.assertEqual([proof[k] for k in ("crashes","units","samples","short_bytes",
            "verified_before_retry","verified_after_retry")],[12,3,16,4096,2,3])
        self.assertFalse(proof["release"])
        j = original["journey"]
        for keys,value in [
                (("journey","lines",0,"order"),"other"),
                (("journey","client","binds"),["/export"]),
                (("journey","attempts",1,"armed"),True),
                (("journey","attempts",2,"reply","size"),136096),
                (("journey","attempts",2,"reply","orders",1,"stored"),j["orders"][1]["stored"]),
                (("journey","attempts",4,"last","monitor","rows",0,"value",1),"1"),
                (("journey","attempts",5,"last","allowed"),True),
                (("journey","attempts",6,"reply","status"),200),
                (("journey","endpoints",1,"logs","west","trace",2,1),"duplicate"),
                (("journey","stages",1,"books","verified","posted"),["early"]),
                (("journey","stages",3,"books","verified","held"),[]),
                (("journey","stages",5,"books","published","added"),["double"]),
                (("journey","stages",1,"at"),j["end"]),
                (("journey","retention_byte_ns"),0),
                (("journey","first_restore",2,"fields","rng"),True),
                (("journey","first_restore",2,"random_probe",1),j["first_restore"][2]["random_probe"][0]),
                (("journey","challenges",1),j["challenges"][0]),
                (("proofs",0,"binding","run"),"51312011017"),
                (("proofs",2,"binding","challenge"),j["challenges"][0]),
                (("journey","first_restore",1,"binding","event"),j["lines"][0]["event"])]:
            with self.subTest(keys=keys):
                altered = deepcopy(original)
                dst = altered
                for k in keys[:-1]:
                    dst = dst[k]
                dst[keys[-1]] = value
                with self.assertRaises(ValueError):
                    check(altered)
