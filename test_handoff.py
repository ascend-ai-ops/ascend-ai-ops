from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from engine_path import expected
from handoff_contract import ASK,EXPIRES,REVOKE,ROLLBACK,authorize,route
from handoff_store import Ledger


class GrantBoundary(unittest.TestCase):
    def test_approval_expiration(self):
        grant = dict(scope="one",asked=ASK,issued=EXPIRES-2,sent=EXPIRES-1,probe=expected(0))
        self.assertEqual(authorize("one",grant,EXPIRES-1,0),"active")
        self.assertEqual(authorize("one",grant,EXPIRES,0),"expired_at_use")
        self.assertEqual(authorize("one",dict(grant,issued=EXPIRES,sent=EXPIRES),EXPIRES,0),"expired_at_issue")
        with self.assertRaises(ValueError):
            authorize("two",grant,EXPIRES-1,0)
        with self.assertRaises(ValueError):
            authorize("one",dict(grant,probe=expected(0,True)),EXPIRES-1,0)

    def test_no_fallback_to_revoked(self):
        case = dict(old="revoke")
        self.assertEqual(route(case,0,REVOKE-1,False),(0,REVOKE))
        self.assertEqual(route(case,0,REVOKE,False),(None,None))
        self.assertEqual(route(case,0,ROLLBACK-1,True),(1,ROLLBACK))
        self.assertEqual(route(case,0,ROLLBACK,True),(None,None))
        self.assertEqual(route(dict(old="retain"),0,ROLLBACK,True),(2,None))

    def test_delivery_replay_and_freeze(self):
        with TemporaryDirectory() as root:
            path = Path(root)/"order"
            key = "1/0"
            store = Ledger(path,"source",[key])
            self.assertEqual(store.accept("source",key,0,expected(0),1)[0],"discard")
            for scope,id_,i,body in (("target",key,0,expected(0)),("source","2/0",0,expected(0)),
                                    ("source",key,1,expected(1)),("source",key,0,expected(0,True))):
                with self.assertRaises(ValueError):
                    store.accept(scope,id_,i,body)
            action,stamp = store.accept("source",key,0,expected(0))
            self.assertEqual(action,"accept")
            store.close()
            with self.assertRaises(ValueError):
                Ledger(path,"source",[key,"2/0"])
            reopened = Ledger(path,"source",[key])
            self.assertEqual(reopened.accept("source",key,0,expected(0)),("repeat",stamp))
            self.assertEqual(len(reopened.seal()),1)
            with self.assertRaises(ValueError):
                reopened.accept("source",key,0,expected(0))
            reopened.close()
