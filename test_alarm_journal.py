from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic_ns
import unittest
from unittest.mock import patch
from uuid import uuid4

from alarm_journal import AGE, Dispatch, PAIR, create, operate, read


class Journal(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = str(Path(folder.name)/"alarms.db")
        self.scope = ["blue","train-1","trial"]
        create(self.path,self.scope)

    def key(self,phase="other_free"):
        return phase,uuid4().hex,monotonic_ns()

    def action(self,key,op):
        return operate(self.path,self.scope,*key,op)["outcome"]

    @patch.dict("os.environ",METER_LAYOUT="sliced")
    def test_short_lock_wait_stays_bound_to_original_probe(self):
        from contextlib import closing
        from time import sleep
        from alarm_journal import connect
        with closing(connect(self.path)) as holder, ThreadPoolExecutor(1) as executor:
            holder.execute("BEGIN IMMEDIATE")
            key = self.key()
            call = executor.submit(self.action,key,"reserve")
            sleep(.035)
            holder.rollback()
            self.assertEqual(call.result(),"reserved")
        self.assertEqual(self.action(key,"reserve"),"duplicate")
        self.assertEqual(self.action(("busy",key[1],monotonic_ns()),"reserve"),"reused")
        expired = ("moving",uuid4().hex,monotonic_ns()-AGE)
        self.assertEqual(self.action(expired,"reserve"),"expired")
        self.assertEqual(self.action(expired,"claim"),"refused")
        self.assertEqual(len(read(self.path)["events"]),5)

    def test_reconcile_after_exit(self):
        service = Dispatch(self.path,self.scope)
        try:
            key = self.key()
            self.assertEqual(service.ask(key,"reserve")["outcome"],"reserved")
            self.assertEqual(service.ask(key,"claim")["outcome"],"claimed")
            end = monotonic_ns()
            self.assertEqual(service.complete(key,end,PAIR),dict(end=end,ids=PAIR))
        finally:
            service.stop()
        self.assertEqual([x[1] for x in service.exits],[75,0])
        self.assertNotEqual(service.exits[0][0],service.exits[1][0])
        self.assertEqual([e["outcome"] for e in read(self.path)["events"]],
                         ["reserved","claimed","completed","resolved","duplicate","duplicate"])

    def test_unknown_commit_is_not_a_retry(self):
        before = Dispatch(self.path,self.scope)
        key = self.key()
        try:
            before.ask(key,"reserve")
            self.assertEqual(before.ask(key,"claim")["outcome"],"claimed")
            before.child.kill()
        finally:
            before.stop()
        after = Dispatch(self.path,self.scope)
        try:
            self.assertEqual(after.ask(key,"lookup")["outcome"],"uncertain")
            self.assertEqual(after.ask(key,"claim")["outcome"],"duplicate")
            self.assertEqual(after.ask(self.key(),"reserve")["outcome"],"duplicate")
        finally:
            after.stop()

    def test_parallel_requests_and_wrong_scope(self):
        key = self.key("busy")
        self.assertEqual(self.action(key,"reserve"),"reserved")
        with ThreadPoolExecutor(2) as pool:
            results = list(pool.map(lambda _: self.action(key,"claim"),range(2)))
        self.assertEqual(sorted(results),["claimed","duplicate"])
        with self.assertRaisesRegex(ValueError,"unknown order"):
            operate(self.path,["red","train-1","trial"],*key,"claim")
        self.assertEqual(self.action(("moving",key[1],monotonic_ns()),"reserve"),"reused")

    def test_held_at_deadline_and_revoke(self):
        key = self.key("revoked")
        self.assertEqual(self.action(key,"reserve"),"reserved")
        self.assertEqual(self.action(key,"withdraw"),"revoked")
        self.assertEqual(self.action(key,"claim"),"revoked")
        key = self.key("expired")
        self.assertEqual(self.action(key,"reserve"),"reserved")
        with patch("alarm_journal.monotonic_ns",return_value=key[2]+AGE):
            self.assertEqual(self.action(key,"claim"),"expired")
