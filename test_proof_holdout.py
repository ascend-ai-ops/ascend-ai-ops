from unittest import TestCase

from pressure_archive import capture
import proof_holdout as plan
from proof_pipeline import RESERVE
from proof_review import audit


class Holdout(TestCase):
    def test_reserve_source(self):
        _,source,_,_,report = capture(plan.DEVELOPMENT,"pipeline")
        self.assertEqual(report["billable"],9216)
        self.assertEqual(plan.derive(source),RESERVE)
        self.assertEqual(report["modes"]["pruned"]["saved_files"],6)
        self.assertTrue(all(r["status"]=="reject" for r in report["reviews"].values()))

    def test_same_exposures(self):
        rows = list(plan.schedule(42))
        self.assertEqual(len(rows),144)
        for i in range(0,144,8):
            group = rows[i:i+8]
            self.assertEqual(set(c["mode"] for c in group),set(plan.ARMS))
            for c in group[1:]:
                self.assertEqual(dict(c,mode=None,reverse=None),dict(group[0],mode=None,reverse=None))
        self.assertTrue(any(c["proof_ms"]>66 for c in rows))

    def test_gate_must_wait(self):
        case = dict(mode="reserve",ms=0,at=6,proof_ms=0,proof_at=4,priority=[],arrivals=[0,0])
        def event(i,begin,finish,proof):
            return dict(index=i,answer=[1],state="accept",dispatch=begin,rpc=begin,
                        submitted=begin+1,checked=begin+2,returned=begin+3,collected=begin+4,
                        enqueued=begin+5,started=begin+6,admitted=begin+6,writing=begin+7,
                        consumed=begin+8,finished=finish,proof_started=proof,proof_ready=proof,
                        accounted=proof+1,released=finish+1,writer_id=1,witness_id=2,limit=100)
        row = dict(begin=1,finish=101,events=[event(0,2,11,28),event(1,13,25,30)])
        with self.assertRaisesRegex(ValueError,"unpaid predecessor"):
            audit(case,row)
