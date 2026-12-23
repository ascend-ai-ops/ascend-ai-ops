from array import array
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from numeric_review import audit, delta, LENGTHS, read_raw


class FloatingEvidence(unittest.TestCase):
    def test_bytes(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)/"sample"
            content = array("f",[1,2,3]).tobytes()
            manifest = {"values":[3,sha256(content).hexdigest()]}
            path.write_bytes(content)
            self.assertEqual(list(read_raw(path,manifest)["values"]),[1,2,3])
            for broken in (content[:-1],content+b"X",content[::-1]):
                path.write_bytes(broken)
                with self.assertRaises(ValueError):
                    read_raw(path,manifest)
            content = array("f",[float("inf")]).tobytes()
            path.write_bytes(content)
            with self.assertRaises(ValueError):
                read_raw(path,{"values":[1,sha256(content).hexdigest()]})

    def test_delta(self):
        before = {name:array("f",[1,2,3]) for name in LENGTHS}
        after = dict(before,gradient=array("f",[1,-2,4]))
        self.assertEqual(delta(before,after),{"gradient":[2,4.,1,2.,-2.]})


RUN = "51296944828"
COMMIT = "5dd0114f41b34e5031665f9bdfa279283205f9e3"


class CpuArchive(unittest.TestCase):
    def setUp(self):
        self.folder = Path(__file__).with_name("examples")
        raw = (self.folder/f"numeric-{RUN}.json").read_bytes()
        self.assertEqual(sha256(raw).hexdigest(),"9c951593c063856f10ed6a9e6753b5e37159ad73394cd10e86026e98ebd5d2be")
        self.report = json.loads(raw)

    def test_observations(self):
        summary = audit(self.report,COMMIT,RUN)
        self.assertIsNone(summary["a.native/b.native"]["first"])
        self.assertEqual(summary["a.native/c.native"]["first"],"attention")
        self.assertEqual(summary["a.mkl/c.mkl"]["first"],"update")
        self.assertEqual(summary["a.native/c.native"]["final_count"],7683)

    def test_first_and_last_vectors(self):
        import base64
        import zlib
        from key_review import compare
        raw = (self.folder/f"weights-{RUN}.json").read_bytes()
        self.assertEqual(sha256(raw).hexdigest(),"100312c7ee4020a7251e82db393b1b92e23283180a24ab6d2e2ea4eeb62ae179")
        packed = json.loads(raw)
        for stage in ("update","policy-3"):
            weights = []
            for tag in "ac":
                raw = zlib.decompress(base64.b64decode(packed[tag][stage],validate=True))
                signature = self.report["nodes"][tag]["trials"]["native"]["sections"][stage][1]
                self.assertEqual(sha256(raw).hexdigest(),signature)
                weights.append(array("f",raw))
            r = compare(*weights)
            n,peak,index,x,y = self.report["comparisons"]["a.native/c.native"][stage]
            self.assertEqual([n,peak,index],[r["changed"],r["peak"],3808])
            self.assertEqual([x,y],[weights[0][index],weights[1][index]])
            self.assertGreater(r["key_squared"],9999*r["rest_squared"])

    def test_rejects_bad_measurements(self):
        for fault in ("observer","base","count","peak","drop","build","source"):
            d = deepcopy(self.report)
            a = d["nodes"]["a"]
            delta = d["comparisons"]["a.native/c.native"]
            if fault=="observer":
                a["trials"]["plain"]["losses"][0] = 123
            if fault=="base":
                a["trials"]["mkl"]["stages"][0]="0"*64
            if fault=="count":
                delta["update"][0]=999999
            if fault=="peak":
                delta["update"][1]=0
            if fault=="drop":
                delta.pop("attention")
            if fault=="build":
                a["lib"]="1"*64
            if fault=="source":
                a["tag"]="b"
            with self.subTest(fault=fault),self.assertRaises(ValueError):
                audit(d,COMMIT,RUN)


class DriftStudy(unittest.TestCase):
    def test_replay_all_final_vectors(self):
        from drift_questions import replay
        result = replay()
        for peak in result["hotspots"].values():
            self.assertEqual(peak["region"],"block.self_attn.in_proj_bias.key")
            self.assertGreater(peak["share"],.9999)
        self.assertEqual([(q["pair"],q["same_cpu"],q["exact"]) for q in result["questions"]],
                         [("ac",True,False),("bc",False,True)])
        self.assertIn("residual_regression/bd",result["findings"]["native"]["objections"])
        self.assertIn("quality/b",result["findings"]["mkl"]["objections"])
        self.assertFalse(result["release"])

    def test_no_hotspot_if_equal(self):
        from drift_questions import rank
        self.assertEqual(rank([],array("f",[1])*9380,array("f",[1])*9380),[])

    def test_reject_invalid_comparisons(self):
        from key_review import audit as check
        archive = Path(__file__).with_name("examples").joinpath("keys-51298078679.json")
        for fault in ("dropped","mask","plain","peak","optimizer","model","version","layout"):
            d = json.loads(archive.read_bytes())
            arms = d["nodes"]["a"]["arms"]
            if fault=="dropped":
                d["deltas"].pop("ac")
            if fault=="mask":
                arms["native_zero"]["key_nonzero"]=32
            if fault=="plain":
                arms["plain"]["flat"]="0"*64
            if fault=="peak":
                d["deltas"]["ad"]["native"]["peak"]=0
            if fault=="optimizer":
                arms["native_zero"]["steps"]=62
            if fault=="model":
                arms["native"]["initial"]="0"*64
            if fault=="version":
                arms["mkl"]["scores"][0]["version"]=0
            if fault=="layout":
                arms["mkl"]["layout"][3][1]=0
            with self.subTest(fault=fault),self.assertRaises(ValueError):
                check(d,"4585584dc8d51f7060602836eea4132c577b960c","51298078679")
