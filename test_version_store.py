from hashlib import sha256
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from unittest.mock import patch
import unittest

from recovery_fence import history
from version_reader import exchange, retrieve
from version_store import Endpoint, install, operate, snapshot
from version_trial import exercise


def local():
    with TemporaryDirectory() as directory:
        board = Path(directory)/"board"
        data = [b"step-1",b"step-2",b"step-3"]
        blob = b"".join(data)
        config = dict(scope="1"*64,digest=sha256(blob).hexdigest(),size=len(blob),proofs=[1,2,3])
        files = [[len(x),sha256(x).hexdigest()] for x in data]
        config['files'] = files
        install(board,config,blob)
        def verify(dest,request):
            if [(dest/f"{i}.pt").read_bytes() for i in (1,2,3)]!=data:
                raise ValueError("different bytes")
            return dict(anchor=request["anchor"],challenge=request["challenge"],proofs=[1,2,3])
        with ThreadingHTTPServer(("127.0.0.1",0),Endpoint) as server:
            server.board = board
            worker = Thread(target=server.serve_forever,args=(.02,))
            worker.start()
            def control(op,*args):
                if op in ("save","load"):
                    return snapshot(board,args[0],op=="load")
                if op=="audit":
                    return history(board)
                return operate(board,op)[2]
            def reader(op,body):
                if op=="finish":
                    return exchange(server.server_address,op,body,0)[0]
                return retrieve(server.server_address,files=files,verify=verify,**body)
            try:
                return exercise(control,reader),config
            finally:
                server.shutdown()
                worker.join()


class VersionStore(unittest.TestCase):
    def test_no_retry_refund_or_expiry_extension(self):
        with TemporaryDirectory() as directory:
            board = Path(directory)/"board"
            install(board,dict(size=1,digest=sha256(b"x").hexdigest(),scope="scope",proofs=[]),b"x")
            for i in range(4):
                grant = operate(board,"issue")[2]
                code,data,_ = operate(board,"fetch",dict(ticket=grant))
                self.assertEqual((code,data),(200,b"x") if i<3 else (409,b""))
                operate(board,"revoke")
            ticket = operate(board,"issue")[2]
            with patch("recovery_fence.monotonic_ns",return_value=ticket["expires"]):
                self.assertEqual(operate(board,"fetch",dict(ticket=ticket))[0],403)

    def test_loopback(self):
        result,config = local()
        self.assertEqual([[c["status"] for c in v["calls"]] for v in result["reads"][:-1]],
                         [[403],[412],[503],[403],[422],[412],[200],[200]])
        self.assertEqual(sorted(c["status"] for c in result["reads"][-1]["calls"]),[200,409])
        self.assertEqual([r["status"] for r in result["submissions"]],[403,422,503,412,409,422,200,409])
        from version_review import check_calls
        from copy import deepcopy
        def review(data):
            return check_calls(data,config["scope"],config["proofs"],config["files"])
        self.assertEqual(review(result)["accepted"],1)
        for path,value in [(("trail",5,"observed"),2),(("trail",2,"publication",0),"0"*64),
                           (("reads",6,"answer","proofs"),[1,2]),(("submissions",1,"status"),200),
                           (("trail",33,"left"),1),(("trail",23,"held"),False),
                           (("trail",23,"recheck","ns"),0),(("reads",8,"calls",0,"elapsed_ns"),0),
                           (("release",),True)]:
            edited = deepcopy(result)
            ptr = edited
            for field in path[:-1]:
                ptr = ptr[field]
            ptr[path[-1]] = value
            with self.subTest(field=path),self.assertRaises(ValueError):
                review(edited)

    def test_first_order(self):
        from version_review import audit
        from test_recovery_site import archive
        import json
        anchor = "6d50117f1d5e19fa7407ae5a299066b6bdbc035d981ebb353481fc85a5fd2bde"
        raw = archive("journey-51334017815.json",anchor)
        v = json.loads(archive("version-check-51334017815.json",
                      "f2c04bc2123f5ed7b2bd498cadd4165f74f6b38278f122b2120f299bb1be5e10"))
        result = audit(raw,v,"cd35f35317720a41cf6c32917ff0e9f3aa548eb5","51334017815",anchor)
        self.assertEqual((result["accepted"],result["transferred"],result["storage_recheck_ns"]),
                         (1,1224864,[]))
