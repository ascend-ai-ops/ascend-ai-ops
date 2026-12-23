import unittest
from engine_authority import Authority,decision
from engine_path import expected


class Recovery(unittest.TestCase):
    def test_commit_gap(self):
        for fault,action in (("none","write"),("before","write"),("after","read")):
            with self.subTest(fault=fault),Authority("run",fault) as a:
                self.assertEqual(a.decide(0,expected(0)),1)
                self.assertEqual(a.decide(1,expected(0,True)),2)
                data = a.snapshot()
                self.assertEqual(len(data["receipts"]),2)
                self.assertEqual(data["events"][1]["action"],action)
                self.assertEqual(data["events"][1]["pid"],data["pids"][int(fault!="none")])
                self.assertEqual(data["receipts"][1]["writer"],data["pids"][int(fault=="before")])
                for scope,phase,checksum in (("run",0,expected(0)),("run",1,expected(0)),
                                             ("other",1,expected(0,True))):
                    with self.assertRaises(ValueError):
                        decision(a.path,scope,phase,checksum)
                self.assertEqual(data,a.snapshot())

    def test_probe_is_required(self):
        with Authority("bound","none") as a:
            for phase in (1,0):
                with self.assertRaises(ValueError):
                    decision(a.path,"bound",phase,expected(0,True))
            self.assertEqual(a.snapshot()["epoch"],0)

    def test_reviewer_checks_which_process_committed(self):
        from time import monotonic_ns
        from engine_restart import scope
        from engine_recovery_review import check_journal
        for mode in ("before","after","none"):
            label = "decoder-replace@"+mode
            bound = scope({},"a",100,1,label)
            with Authority(bound,mode) as a:
                ready = [monotonic_ns(),monotonic_ns()]
                changes = []
                for phase in (0,1):
                    stamp = monotonic_ns()
                    checksum = expected(0,phase==1)
                    a.decide(phase,checksum)
                    changes.append([phase,stamp,stamp,stamp,monotonic_ns(),checksum])
                journal = a.snapshot()
                row = dict(path="decoder-replace",treatment=label,journal=journal,ready=ready,changes=changes)
                check_journal(row,{},"a",100,1)
                with self.assertRaisesRegex(ValueError,"scope"):
                    check_journal(row,{},"a",101,1)
                journal["receipts"][1]["writer"] = 0
                journal["events"][1]["receipt"]["writer"] = 0
                with self.assertRaisesRegex(ValueError,"writer"):
                    check_journal(row,{},"a",100,1)
