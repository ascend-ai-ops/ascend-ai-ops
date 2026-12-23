from unittest import TestCase

from sharing_evidence import load,replay,table
from sharing_gate import CASES,Gate,decode,lines,readings
from sharing_watch_review import REASONS


class GateTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load()
        cls.report = replay(cls.data)
        cls.gauges = table(cls.report)

    def test_one_eligible_combination(self):
        self.assertEqual([m for m,v in self.report["summary"].items() if v["decision"]=="retest"],["both"])
        self.assertEqual(sum(self.gauges[g+"/both"]["timely"] for g in "AB"),2880)
        self.assertFalse(self.report["release"])

    def test_gate(self):
        gate = Gate(self.gauges)
        for i,case in enumerate(CASES):
            now = 1_000_000+i*1000
            d = dict(up=int(case!="down"),**readings(case,i,now,self.gauges))
            result = gate.observe(d,now)
            self.assertEqual(result["reason"],REASONS.get(case,"eligible"))
            self.assertEqual(result["action"],"open" if case=="confirm" else ("drain" if case in REASONS else "hold"))
            self.assertFalse(result["release"])
        self.assertEqual(gate.epoch,8)
        self.assertFalse(gate.active)

    def test_invalid_measurements(self):
        gate = Gate(self.gauges)
        d = dict(up=1,**readings("start",1,100,self.gauges))
        gate.observe(d,100)
        bad = dict(up=1,**readings("confirm",2,500,self.gauges))
        bad["values"]["A/free"]["steps"] += 1
        self.assertEqual(gate.observe(bad,501)["reason"],"incomplete")
        self.assertEqual(len(list(lines(readings("start",2,500,self.gauges)))),86)
        item = {"metric":{"__name__":"up","job":"sharing","instance":"127.0.0.1:8102"},"value":[0,"1"]}
        self.assertRaises(ValueError,decode,[item,item])

    def test_clear_frames_do_not_undo_repeat_veto(self):
        from sharing_gate import WITH_VETO
        from sharing_repeat import denied_table
        denied = denied_table()
        gate = Gate(self.gauges,denied)
        actions = []
        for i,case in enumerate(WITH_VETO):
            now = 1_000_000+i*1000
            src = denied if case=="review" else self.gauges
            d = dict(up=int(case!="down"),**readings(case,i,now,src))
            result = gate.observe(d,now)
            actions.append(result["action"])
            if i>=WITH_VETO.index("review"):
                self.assertEqual(result["reason"],"repeat_veto")
        self.assertEqual(actions[-6:],["hold","open","drain","hold","hold","hold"])
        self.assertFalse(gate.active)
