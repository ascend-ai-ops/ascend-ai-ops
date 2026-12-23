from contextlib import closing
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import json
import unittest

from file_gate import Catalog
from meter_outbox import request, settlement
from meter_service import server, snapshot
from restart_trial import exercise, LastUpdate


class Restart(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with TemporaryDirectory() as root:
            path = Path(root)/"receiver.db"
            with server(path,"127.0.0.1",0,lose_at=5) as srv:
                thread = Thread(target=srv.serve_forever,args=(.02,),daemon=True)
                thread.start()
                workers = [LastUpdate(),LastUpdate()]
                def produce(i,g,lookup):
                    return workers[i].handle(g,lookup,compute)
                def compute(g):
                    with closing(Catalog(root)) as c:
                        step,data = c.read(g)
                    return step+1,bytes([step+1]),sha256(data).hexdigest() if data else None
                try:
                    addr = "127.0.0.1:"+str(srv.server_port)
                    cls.d = exercise(root,"lab","test",["101","102"],produce,addr)
                    cls.receiver = snapshot(path,"lab")
                    bad = dict(cls.receiver["events"][0],compute=17)
                    try:
                        request(addr,"/receive",bad)
                    except ValueError:
                        pass
                    else:
                        raise AssertionError("meter accepted conflicting replay")
                finally:
                    srv.shutdown()
                    thread.join()
            # A new service using the same storage must retain the dispute.
            with server(path,"127.0.0.1",0):
                cls.conflict = snapshot(path,"lab")

    def test_recovery(self):
        d = self.d
        self.assertEqual(d["settled"],"matched")
        self.assertEqual(d["inbox"],self.receiver)
        self.assertEqual(len({r["pid"] for r in d["exits"] if r["code"]==-9}),12)
        self.assertEqual(len(self.receiver["visits"]),14)
        self.assertEqual(len(self.receiver["events"]),11)
        self.assertEqual(d["exits"][4]["evidence"],d["exits"][3]["evidence"])
        self.assertEqual(d["exits"][9]["evidence"]["received"],5)
        self.assertEqual(d["exits"][9]["evidence"]["sent"],4)
        self.assertEqual(d["retained"],[0,1,3,0])

    def test_conflict(self):
        self.assertEqual(self.receiver["events"],self.conflict["events"])
        self.assertEqual(settlement("lab",self.d["records"],self.conflict),"disputed")

    def test_pair_omitted(self):
        data = deepcopy(self.receiver)
        data["events"][1:3] = []
        self.assertEqual(sum(r["units"] for r in data["events"]),3)
        self.assertEqual(settlement("lab",self.d["records"],data),"pending")

    def test_wrong_lease_same_owner_epoch(self):
        data = deepcopy(self.receiver)
        a,b = data["events"][2],data["events"][5]
        self.assertEqual((a["compute"],a["owner"],a["step"]),(b["compute"],b["owner"],b["step"]))
        self.assertNotEqual(a["lease_id"],b["lease_id"])
        b["lease_id"] = a["lease_id"]
        self.assertEqual(settlement("lab",self.d["records"],data),"disputed")

    def test_indeterminate_dispatch(self):
        with TemporaryDirectory() as root, server(Path(root)/"m.db","127.0.0.1",0) as srv:
            thread = Thread(target=srv.serve_forever,args=(.02,),daemon=True)
            thread.start()
            calls = []
            def missing(i,g,lookup):
                calls.append(lookup)
                if lookup:
                    return None
                return 1,b"submitted",None
            try:
                with self.assertRaisesRegex(PermissionError,"unconfirmed"):
                    exercise(root,"lab","test",["101","102"],missing,
                             "127.0.0.1:"+str(srv.server_port),stops=((0,"result"),))
            finally:
                srv.shutdown()
                thread.join()
            self.assertEqual(calls,[False,True])
            with closing(Catalog(root)) as c:
                self.assertEqual(c.desk.snapshot(("blue","train-1"))[2],"manual")
                self.assertEqual(c.pool.used(),(300,800,4,25))
                self.assertEqual(c.db.execute("SELECT count(*) FROM outbox").fetchone()[0],0)
                self.assertEqual(c.db.execute("SELECT count(*) FROM leases WHERE closed IS NULL").fetchone()[0],1)

    def test_first_trace(self):
        from restart_review import audit
        data = Path(__file__).with_name("examples").joinpath("restart-51293256042.json").read_bytes()
        self.assertEqual(sha256(data).hexdigest(),"7f3744644ae8b372149bd8fc0d4923897ac2775e1af2a5c01a705c18b55fc672")
        result = audit(json.loads(data),"ee1ef9ae9804853531f11b5ab6a63f3353d01d7e","51293256042")
        self.assertEqual((result["crashes"],result["units"]),(9,3))


class RestartArchive(unittest.TestCase):
    def setUp(self):
        raw = Path(__file__).with_name("examples").joinpath("restart-51294078014.json").read_bytes()
        self.assertEqual(sha256(raw).hexdigest(),"1ebf73da1a16f3ccbcd3a13afa598ccd62ad775ad20141244f89373c6cf6e5b2")
        self.d = json.loads(raw)

    def review(self,data):
        from restart_review import audit
        return audit(data,"cceb538b28802c868340ebf9f5fa7637e4e643f4","51294078014")

    def test_three_sides(self):
        self.assertEqual(self.review(self.d),dict(crashes=12,attempts=7,published=3,deliveries=14,
                        unique=11,units=3,bytes_retained=408288,release=False))
        self.assertEqual(settlement(self.d["run"],self.d["records"],self.d["receiver"]),"matched")

    def test_reject_corruptions(self):
        for fault in ("orphan","snapshot","duplicate","lookup","actor","meter","reversal","held",
                      "attempt","sent","lease","tensor","manual","step","body"):
            d = deepcopy(self.d)
            if fault=="orphan":
                d["exits"][0]["evidence"]["active"]=1
            if fault=="snapshot":
                d["exits"][4]["evidence"]["out"]+=1
            if fault=="duplicate":
                d["receiver"]["visits"].pop(1)
            if fault=="lookup":
                d["lookups"][0][-1]="0"*64
            if fault=="actor":
                d["training"].append(d["training"][2])
            if fault=="meter":
                del d["receiver"]["events"][1:3]
                del d["inbox"]["events"][1:3]
            if fault=="reversal":
                d["receiver"]["events"][1]["reverses"]=d["receiver"]["events"][0]["event"]
            if fault=="held":
                d["retained"][2]+=1
            if fault=="attempt":
                d["assignments"][2][2]=0
            if fault=="sent":
                d["outbox"][4][1]=0
            if fault=="lease":
                d["records"][2][1]=d["records"][0][1]
            if fault=="tensor":
                d["proofs"][1]["next_state"]["adam"]=False
            if fault=="manual":
                d["observed"].remove(["approved","manual"])
            if fault=="step":
                d["steps"][1][0]=1
            if fault=="body":
                d["receiver"]["events"][0]["units"]=True
            with self.subTest(fault=fault),self.assertRaises(ValueError):
                self.review(d)
