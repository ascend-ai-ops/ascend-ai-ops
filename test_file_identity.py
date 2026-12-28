from copy import deepcopy
import unittest

from file_identity import experiment
from identity_review import audit


class FileIdentity(unittest.TestCase):
    def test_meter_consumer_uses_the_checked_copy(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from file_identity import verified_bytes
        from recovery_orders import read_pinned
        from rewind_review import ORIGINAL

        run, _, digest = ORIGINAL
        raw = read_pinned(run, {"fork": digest})["fork"]
        with TemporaryDirectory() as root:
            path = Path(root) / "meter"
            path.write_bytes(raw)
            with path.open("rb") as original:
                other = path.with_suffix(".new")
                other.write_bytes(raw)
                other.replace(path)
                with self.assertRaisesRegex(ValueError, "original_unconfirmed"):
                    verified_bytes(path, "object", len(raw), digest, original=original)
                accepted = verified_bytes(path, "bytes", len(raw), digest)
            path.write_bytes(b"!" + raw[1:])
            with self.assertRaisesRegex(ValueError, "digest_mismatch"):
                verified_bytes(path, "bytes", len(raw), digest)
            self.assertEqual(json.loads(accepted)["run"], run)

    def test_real_reopen_and_shifted_challenges(self):
        report = dict(experiment(),commit="dev",run="local")
        result = audit(report,"dev","local")
        self.assertEqual(result["decisions"],"reject")
        self.assertEqual(result["checked_deliveries"],dict(bytes=4,object=2))
        paths = [(("release",),True),(("extra","delivered","bytes"),"bad"),
                 (("challenges",2,"delivered","object"),report["challenges"][0]["delivered"]["object"]),(("challenges",1,"held","links"),0),
                 (("development",1,"consumer","original"),True),
                 (("challenges",2,"seed"),report["challenges"][1]["seed"]),
                 (("proposals","object","shifted","false_accept"),0),
                 (("challenges",-1,"final_held","links"),1)]
        for path,value in paths:
            edited = deepcopy(report)
            entry = edited
            for key in path[:-1]:
                entry = entry[key]
            entry[path[-1]]=value
            with self.subTest(path=path),self.assertRaises(ValueError):
                audit(edited,"dev","local")

    def test_first_rejections(self):
        import json
        from test_recovery_site import archive
        raw = archive("file-identity-51331342792.json",
                      "2c437a1878fcf855173016d55665408b35790a1baace0b5c1c97d5bb04780dc2")
        result = audit(json.loads(raw),"aebfad627c98a580196d341c3a72272fcc55193a","51331342792")
        self.assertIsNone(result["checked_deliveries"])
        self.assertEqual([r["false_accept"] for r in result["shifted"].values()],[3,4])

    def test_consumption_archive(self):
        import json
        from test_recovery_site import archive
        raw = archive("file-identity-51332221242.json",
                      "1dd0d72db412ed85edb121c717dfac10d8075d7375389e674618edb92bda3952")
        report = json.loads(raw)
        result = audit(report,"f2ed8d21b8e508ec0f344ea82d2c597f7b336e04","51332221242")
        self.assertEqual(result["checked_deliveries"],dict(bytes=4,object=2))
        self.assertFalse(result["release"])
        self.assertEqual(report["extra"]["delivered"],dict(bytes=None,object=None))
        for group in ("development","challenges"):
            equal, = [e for e in report[group] if e["action"]=="replace_equal"]
            self.assertIsNotNone(equal["delivered"]["bytes"])
            self.assertIsNone(equal["delivered"]["object"])
