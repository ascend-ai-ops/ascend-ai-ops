from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from unittest import TestCase

from assistant_drill import Desk
from lease_ledger import Ledger,SCOPE
from relay_contract import accept,claim,contract,eligible,stage

SHA,RUN = "f"*40,"0000-1"


def scenario():
    prior = json.loads(Path(__file__).with_name("examples").joinpath("migration-51411099266.json").read_bytes())
    def machine(site):
        trial = prior[site]["trials"]["fixed"][0]
        return dict(trial["identity"],baseline=trial["rows"],emulator=prior[site]["emulator"])
    a,b = machine("source"),machine("b")
    old = a["boot"]+"/12"
    blobs = [b"first",b"second"]
    source = dict(policy=['v1',1,'retired',2,0],machine=a,contract=contract(SHA,RUN),slot=[1,0,1],owner=old,
                  dead=True,closed=[[old,1,"released"]],lost=3,stale="denied",blocked="denied",
                  prepared=deepcopy(a["baseline"][:3]),receipts=["committed"]*2,
                  sizes=list(map(len,blobs)),steps=[[i,old,1,sha256(blob).hexdigest()]
                                                     for i,blob in enumerate(blobs,1)])
    return source,b,blobs


class LeaseTransfer(TestCase):
    def test_no_claim_on_live_or_incompatible_source(self):
        src,dst,_ = scenario()
        self.assertTrue(eligible(src,dst,SHA,RUN))
        for name,value in (("slot",[1,0,0]),("dead",False),("blocked","allowed"),
                           ("closed",[]),("steps",src["steps"][:1]),("stale","committed")):
            with self.subTest(name=name),self.assertRaises(ValueError):
                claim(dict(src,**{name:value}),dst,SHA,RUN)
        with self.assertRaises(ValueError):
            claim(src,dst,SHA,"other-run")
        with self.assertRaises(ValueError):
            claim(src,src["machine"],SHA,RUN)
        dst["baseline"][1]["adam"]="f"*64
        with self.assertRaises(ValueError):
            claim(src,dst,SHA,RUN)

    def test_atomic_receipt_and_repeat_after_restart(self):
        src,dst,blobs = scenario()
        permit = claim(src,dst,SHA,RUN)
        new = dst["boot"]+"/12"
        with TemporaryDirectory() as root:
            with closing(Desk(root)) as desk:
                desk.configure(SCOPE,"v1")
                desk.change(SCOPE,"v1",mode="awaiting_transfer")
                ledger = Ledger(desk)
                for data,grant in ((blobs[::-1],permit),(blobs[:1],permit),(blobs,dict(permit,epoch=5))):
                    with self.assertRaises(ValueError):
                        accept(ledger,src,dst,grant,data,SHA,RUN,new)
                self.assertEqual(ledger.receipts(),[])
                self.assertEqual(desk.current(SCOPE)[1:],("awaiting_transfer",2))
            gate = Barrier(2)
            def compete(index):
                with closing(Desk(root)) as desk:
                    store = Ledger(desk)
                    gate.wait(timeout=5)
                    try:
                        return accept(store,src,dst,permit,blobs,SHA,RUN,new+str(index))
                    except PermissionError:
                        return None
            with ThreadPoolExecutor(2) as pool:
                tokens = list(pool.map(compete,(0,1)))
            self.assertEqual(tokens.count(None),1)
            win = 1-tokens.index(None)
            owner = new+str(win)
            with closing(Desk(root)) as desk:
                store = Ledger(desk)
                self.assertEqual(store.read(tokens[win],owner),(2,b"second"))
                self.assertEqual(store.commit(tokens[win],owner,3,b"third"),"committed")
                self.assertEqual(store.commit(tokens[win],owner,3,b"third"),"duplicate")
                store.close(tokens[win],owner)
                with self.assertRaises(PermissionError):
                    accept(store,src,dst,permit,blobs,SHA,RUN,new)
                self.assertEqual(len(store.receipts()),3)

    def test_stale_preparation_cannot_unlock_a_new_order(self):
        from relay_contract import fresh
        check = dict(contract=contract(SHA,RUN),end=[100,300])
        fresh(check,100,SHA,RUN)
        for when,name in ((99,RUN),(240_000_000_100,RUN),(102,"different-run")):
            with self.subTest(when=when,name=name),self.assertRaises(ValueError):
                fresh(check,when,SHA,name)

    def test_staging_respects_project_changes(self):
        for role in ("retired","awaiting_transfer"):
            with self.subTest(role=role),TemporaryDirectory() as root,closing(Desk(root)) as desk:
                desk.configure(SCOPE,"v1")
                stage(desk,role)
                self.assertEqual(desk.snapshot(SCOPE),("v1",1,role,2,0))
                with self.assertRaises(PermissionError):
                    stage(desk,role)
            for version,mode in (("v1","manual"),("v2","auto"),("v1","auto")):
                with self.subTest(role=role,version=version,mode=mode),TemporaryDirectory() as root,closing(Desk(root)) as desk:
                    desk.configure(SCOPE,"v1")
                    desk.change(SCOPE,version,mode=mode)
                    before = desk.snapshot(SCOPE)
                    with self.assertRaises(PermissionError):
                        stage(desk,role)
                    self.assertEqual(before,desk.snapshot(SCOPE))

    def test_cannot_take_over_human_control_or_another_version(self):
        src,dst,blobs = scenario()
        grant = claim(src,dst,SHA,RUN)
        for version,mode in (("v1","manual"),("v2","manual"),("v2","awaiting_transfer"),("v1","auto")):
            with self.subTest(mode=mode,version=version),TemporaryDirectory() as root,closing(Desk(root)) as desk:
                desk.configure(SCOPE,"v1")
                desk.change(SCOPE,version,mode=mode)
                store = Ledger(desk)
                before = desk.snapshot(SCOPE)
                with self.assertRaises(PermissionError):
                    accept(store,src,dst,grant,blobs,SHA,RUN,dst["boot"]+"/12")
                self.assertEqual(before,desk.snapshot(SCOPE))
                self.assertFalse(store.receipts())
                self.assertFalse(store.db.execute("SELECT 1 FROM leases").fetchall())
