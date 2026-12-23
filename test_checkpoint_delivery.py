from http.client import HTTPException, HTTPResponse, IncompleteRead
from io import BytesIO
import unittest

from site_path import read_object, MAX_OBJECT


class Response:
    def __init__(self,headers,body):
        self.raw = BytesIO(b"HTTP/1.1 200 OK\r\n"+headers+b"\r\n\r\n"+body)

    def makefile(self,*args):
        return self.raw


def receive(headers,body):
    with HTTPResponse(Response(headers,body)) as res:
        res.begin()
        return read_object(res)


class LengthTest(unittest.TestCase):
    def test_real_checkpoint_size_class(self):
        data = b"x"*136096
        self.assertEqual(receive(b"Content-Length: 136096",data),data)
        with self.assertRaises(IncompleteRead):
            receive(b"Content-Length: 136096",data[:100000])

    def test_unknown_ambiguous_and_over_limit(self):
        for header in (b"Connection: close",b"Content-Length: -1",
                       b"Content-Length: 1\r\nContent-Length: 1",
                       b"Content-Length: 1\r\nTransfer-Encoding: chunked",
                       f"Content-Length: {MAX_OBJECT+1}".encode()):
            with self.assertRaises(HTTPException) as failure:
                receive(header,b"x")
            self.assertNotIsInstance(failure.exception,IncompleteRead)


class RestoreArchive(unittest.TestCase):
    def test_receiver_and_next_update(self):
        from copy import deepcopy
        from hashlib import sha256
        import json
        from pathlib import Path
        from checkpoint_read_review import audit
        raw = Path(__file__).with_name("examples").joinpath("checkpoint-51310257176.json").read_bytes()
        self.assertEqual(sha256(raw).hexdigest(),"1f5311243c41f522115c7e07feb6a6fafdf6edee8999e40b392bfe05aec90339")
        report = json.loads(raw)
        def review(data):
            return audit(data,"603d840cf6685395479d0c1c6230fb852901d52e","51310257176")
        proof = review(report)
        self.assertEqual(proof["received_bytes"],sum(r["size"] for r in report["proofs"]))
        self.assertEqual((proof["received_files"],proof["duplicate_reads_denied"],
                          proof["crashes"],proof["units"]),(3,3,12,3))
        self.assertFalse(proof["release"])
        for keys,value in [
                (("transfer","client","binds"),[["/export",False]]),
                (("transfer","servers",0,"binds",0,1),True),
                (("transfer","servers",2,"container"),report["transfer"]["client"]["container"]),
                (("transfer","servers",0,"receipt","bytes"),100000),
                (("transfer","servers",0,"ledger","trace",2,1),"duplicate"),
                (("transfer","servers",2,"receipt","duplicate"),200),
                (("transfer","orders",2,"stored","tracking"),report["transfer"]["orders"][0]["tracking"]),
                (("transfer","orders",0,"expected"),report["proofs"][1]["file"]),
                (("proofs",2,"next_state","rng"),False),
                (("proofs",1,"fields","adam"),False),
                (("receiver","events",0,"units"),-1)]:
            with self.subTest(keys=keys):
                alternate = deepcopy(report)
                dst = alternate
                for k in keys[:-1]:
                    dst = dst[k]
                dst[keys[-1]] = value
                with self.assertRaises(ValueError):
                    review(alternate)
