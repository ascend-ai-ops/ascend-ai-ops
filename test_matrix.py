import hashlib
import json
from pathlib import Path
import unittest
from matrix_guard import inspect

SHA="73bde73de2e968b8221eed79412af1400269bfc4"
RUNS={"51194467447":"eb54411ee92d74765cf881e638afa6a8749db4d8d2278fb2e4d03eb27adcb7eb","51195035667":"e0f4200d71eaa2467faecfe554f3a4dd929b7a33d38538d260bc19979a9471c0"}


def read(run):
    raw=Path(__file__).with_name("examples").joinpath(f"matrix-{run}.json").read_bytes()
    if hashlib.sha256(raw).hexdigest()!=RUNS[run]:
        raise ValueError("archive changed")
    return json.loads(raw)


class MatrixTest(unittest.TestCase):
    def test_both(self):
        first,second=[inspect(read(run),SHA) for run in RUNS]
        joint=first["results"]["joint"]
        self.assertEqual((joint["passed"],joint["guarded"]),(3,"retain"))
        self.assertEqual(joint["veto"][0]["candidate"]["wait"],192163690)
        self.assertIs(second["auto_promote"],False)

    def test_inconsistent(self):
        for case in ("quality","quota","weight","step","time","engine","policy","version"):
            with self.subTest(case=case),self.assertRaises(ValueError):
                data=read("51194467447")
                r=data["runs"][0]
                if case=="quality":
                    r["records"][0][3][0][0]=8
                if case=="quota":
                    data["quota"]="max 10000"
                if case=="weight":
                    r["checkpoint"]="changed"
                if case=="step":
                    r["training"]["updates"].pop()
                if case=="time":
                    r["records"][0][0]=1
                if case=="engine":
                    r["engine"]="ort"
                if case=="policy":
                    data["admission"]["changing"]["mode"]="experiment"
                if case=="version":
                    r["training"]["final_eval"]["version"]+=1
                inspect(data,SHA)
