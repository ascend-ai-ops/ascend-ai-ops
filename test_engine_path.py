import unittest
from engine_path import AT,PATHS,after_probe,expected,schedule,versions
from engine_review import transitions


class EnginePath(unittest.TestCase):
    def test_matching_and_rotation(self):
        for sample in ("a","b"):
            rows = list(schedule(101,sample))
            self.assertEqual(len(rows),8)
            for path in PATHS:
                self.assertEqual(sorted(r["order"].index(path) for r in rows),list(range(8)))
                chain = versions(path)
                self.assertEqual(chain[0],chain[-1])
                if path.endswith("replace"):
                    self.assertNotEqual(chain[0].split("-")[0],chain[1].split("-")[0])
            for i in range(0,8,2):
                left,right = rows[i:i+2]
                self.assertEqual(len(left["due"]),len(right["due"]))
                self.assertEqual(left["arrival"],right["arrival"])

    def test_probe_outcome_controls_the_transition(self):
        self.assertEqual(after_probe(0,expected(0,True)),0)
        self.assertEqual(after_probe(0,expected(0)),1)
        self.assertEqual(after_probe(1,expected(0)),1)
        self.assertEqual(after_probe(1,expected(0,True)),2)
        with self.assertRaises(ValueError):
            after_probe(2,expected(0))

    def test_stale_after_restore(self):
        case = dict(due=[0,*AT])
        changes = [[k,t+3,t+4,t+5,t+6,expected(0,k==2)] for k,t in enumerate(AT,1)]
        path = "decoder-replace"
        calls = [[t+10,0,t+11,t+12,64,i,1,i,versions(path)[i],expected(i)] for i,t in enumerate(case["due"])]
        row = dict(path=path,begin=1,changes=changes,calls=calls,
                   admissions=[t+9 for t in case["due"]])
        self.assertEqual(transitions(case,row,1)["first_ns"],[11,11])
        calls[2][7:9] = [1,"joint-ort"]
        with self.assertRaisesRegex(ValueError,"stale runtime"):
            transitions(case,row,1)

    def test_quiet_gap_and_independent_wakeup(self):
        from engine_idle import GAP,idle_schedule,PAIRS
        for sample in ("a","b"):
            trials = list(idle_schedule(33,sample))
            for case in trials:
                self.assertFalse(any(AT[1]<=v<AT[1]+GAP for v in case["due"]))
                self.assertTrue(max(case["due"])>AT[1]+GAP)
            for label in PAIRS:
                self.assertEqual(sorted(x["order"].index(label) for x in trials),list(range(8)))
        path = "decoder-replace"
        case = dict(due=[0,AT[0],AT[1]+GAP])
        changes = [[k,t+3,t+4,t+5,t+6,expected(0,k==2)] for k,t in enumerate(AT,1)]
        row = dict(path=path,begin=1,changes=changes,treatment=path+"@before@timer",
                   admissions=[t+9 for t in case["due"]],
                   calls=[[t+10,0,t+11,t+12,64,i,1,i,versions(path)[i],expected(i)]
                          for i,t in enumerate(case["due"])])
        self.assertEqual(transitions(case,row,1)["first_ns"][1],GAP+11)
        row["treatment"] = path+"@before@arrival"
        with self.assertRaisesRegex(ValueError,"probe evidence"):
            transitions(case,row,1)
