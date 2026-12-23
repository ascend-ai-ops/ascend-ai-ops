from unittest import TestCase
from paired_control import partition


class Control(TestCase):
    def test_misses_include_instrumentation(self):
        events = [[10,-1,1,80],[22,0,0,10],[40,-1,1,90]]
        answer = partition(events,[70,72])
        self.assertEqual((answer["model_ns"],answer["hit_ns"],answer["miss_extra_ns"]),(142,10,28))
        for invalid in ([70],[70,72,1],[81,72],[True,72],[70,-2]):
            self.assertRaises(ValueError,partition,events,invalid)

    def test_three_repeated_controls(self):
        from paired_evidence import replay
        r = replay()
        self.assertEqual([r[k] for k in ("pairs","noise_over_ten","reversals","robust_cpu")],[12,4,5,3])
        self.assertFalse(r["release"])
