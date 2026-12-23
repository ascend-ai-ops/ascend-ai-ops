from contextlib import closing
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest

from file_gate import Catalog
from meter_outbox import request, settlement
from meter_service import server, snapshot
from restart_trial import exercise


class Restart(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with TemporaryDirectory() as root:
            path = Path(root)/"receiver.db"
            with server(path,"127.0.0.1",0,lose_at=5) as srv:
                thread = Thread(target=srv.serve_forever,args=(.02,),daemon=True)
                thread.start()
                def produce(i,g):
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
        self.assertEqual(len({r["pid"] for r in d["exits"] if r["code"]==-9}),9)
        self.assertEqual(len(self.receiver["visits"]),14)
        self.assertEqual(len(self.receiver["events"]),11)
        self.assertEqual(d["exits"][2]["evidence"],d["exits"][1]["evidence"])
        self.assertEqual(d["exits"][6]["evidence"]["received"],5)
        self.assertEqual(d["exits"][6]["evidence"]["sent"],4)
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
