import unittest

from topology_draw import proposal
from topology_review import expected,sequence,cleared,predict,score,solo_steps
from cotenant_evidence import load


class Contrast(unittest.TestCase):
    def test_layout(self):
        device = dict(threads=4,cores=2,model="cpu",siblings={"0":"0,2","1":"1,3","2":"0,2","3":"1,3"})
        masks = expected(device)
        self.assertEqual(masks["compact"]["shared"],[0,2])
        self.assertEqual(masks["striped"]["shared"],[0,1])
        for label in "ABCD":
            seq = sequence(label,False)
            self.assertEqual(seq[::-1],sequence(label,True))
            self.assertEqual(len(set(seq)),6)
        device["siblings"]["0"] = "0-1"
        with self.assertRaises(ValueError):
            expected(device)

    def test_reference_contamination(self):
        r = dict(solo=120,shared=dict(resident=90,viable=True,late=0,protected_late=0),
                 apart=dict(resident=100,viable=True,late=0,protected_late=0))
        rows = {"striped":{"fifo":r}}
        self.assertTrue(cleared(r,"shared","apart"))
        self.assertFalse(cleared(r,"apart","solo"))
        self.assertEqual(proposal(rows),predict(rows))
        h = dict(actual=rows,predicted=predict(rows),fresh=True)
        s = score({"A":h})
        self.assertEqual(s["apart"]["resident"],2)
        self.assertEqual(s["solo"]["accepted"],0)
        h["fresh"] = False
        self.assertEqual(score({"A":h})["apart"]["accepted"],0)
        r["solo"] = 100
        self.assertTrue(cleared(r,"shared","solo"))
        r["shared"]["resident"] = 59
        r["solo"] = 50
        self.assertFalse(cleared(r,"shared","solo"))

    def test_clock_and_affinity(self):
        t = load()["early"]["A"]["early"]["pools"]["apart"][0]
        w = t["resident"]["runs"][0]
        def check(mask):
            return solo_steps(w,mask,t["opened"],t["closed"])
        self.assertGreater(check([0,1]),0)
        with self.assertRaises(ValueError):
            check([0,2])
        w["received"] = w["start"]
        with self.assertRaises(ValueError):
            check([0,1])
