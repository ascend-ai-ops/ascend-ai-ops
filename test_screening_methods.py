from itertools import product
import json
from pathlib import Path
import unittest

from screening_methods import development, propose, replay, score


class Methods(unittest.TestCase):
    def test_retrospective_selection(self):
        d = development()
        self.assertEqual(d["searched"],30)
        self.assertEqual(d["history"]["plan"],dict(checks=[1],stop=False))
        self.assertEqual(d["coverage"]["plan"],dict(checks=[1,2,3,4],stop=True))
        self.assertEqual([q["change"] for q in d["questions"]],[2,3,4])
        self.assertTrue(all(not q["write"] for q in d["questions"]))
        folder = Path(__file__).with_name("examples")
        r = replay(json.loads((folder/"journey-51324507301.json").read_bytes()))
        self.assertEqual(r["development"],d)
        self.assertEqual([(x["miss"],x["reject"],x["updates"]) for x in r["observed"]],
                         [(8,0,12),(0,0,36)])
        self.assertEqual(r["passes_contract"],[False,True])
        self.assertFalse(r["release"])
        with self.assertRaises(ValueError):
            replay(json.loads((folder/"journey-51321754395.json").read_bytes()))

    def test_all_boolean_trajectories(self):
        pool = list(product([True,False],repeat=4))
        # Check policy behavior on every pattern, independently of the measured frequencies.
        d = development()
        guarded,history = score([d[key]["plan"] for key in ("coverage","history")],pool)
        self.assertEqual((guarded["miss"],guarded["reject"],guarded["updates"]),(0,0,30))
        self.assertEqual(history["miss"],7)
        for rows in ([pool[0]], [pool[-1]], [[True],[False]]):
            with self.assertRaises(ValueError):
                propose(rows)
