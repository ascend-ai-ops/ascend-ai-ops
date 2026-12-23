from copy import deepcopy
from unittest import TestCase

from clock_review import END
from learning_draw import LABELS,layout
from learning_review import classify,isolated,report
from method_evidence import load


class Calibration(TestCase):
    def test_mirrored_and_balanced(self):
        for g in LABELS:
            self.assertEqual(layout(g),layout(g)[::-1])
            self.assertEqual(set(layout(g)[:2]),{"training-only","free"})
        for i in range(4):
            self.assertEqual(sum(layout(g)[i]=="free" for g in LABELS),2)

    def test_only_on_time_updates_and_no_inference(self):
        w = load()["samples"]["C"]["trials"][0]["receipt"]["runs"][0]
        r = {"mode":"training-only"}
        self.assertRaisesRegex(ValueError,"unexpected inference",isolated,r,w)
        del w["dispatch"]
        for k in ("work_ns","records","stats","switches","threads"):
            w[k] = []
        updates = w["training"]["updates"]
        self.assertGreater(updates[-1][1],END)
        self.assertEqual(isolated(r,w)[0]["steps"],len(updates)-1)
        updates[-1][0] = -1
        self.assertRaisesRegex(ValueError,"learner clock",isolated,r,w)

    def test_categories_and_service(self):
        self.assertEqual([classify(a,b) for a in (99,100) for b in (99,100)],
                         ["both-below","only-alone-below","only-mixed-below","both-clear"])
        a = dict(steps=104)
        b = dict(steps=100,timely=180,protected=list(range(36)),p95_ns=100)
        groups = {i:deepcopy({"training-only":[a,a],"free":[b,dict(b,timely=179)]}) for i in range(4)}
        result = report(groups)
        self.assertEqual((result["median_loss"],result["counts"],result["complete"]),(4,{"both-clear":8},4))
        groups[1]["free"].pop()
        self.assertRaisesRegex(ValueError,"missing pair",report,groups)
