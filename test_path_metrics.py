import unittest
from observability.paths import sample, decide, CASES, TARGET


def vector(index):
    rows = [("up",{},int(index!=7))]
    if index != 7:
        rows.extend(sample(index))
    return [dict(metric=dict(TARGET,__name__=name,**labels),value=[0,str(v)]) for name,labels,v in rows]


class PathSignals(unittest.TestCase):
    def test_modes(self):
        for i,(case,mode,route,capacity) in enumerate(CASES):
            frame,r = decide(vector(i),case in ("stable","stable_again"),True)
            self.assertEqual(frame,None if case=="offline" else i)
            self.assertEqual((r["mode"],r.get("path"),r.get("streams")), (mode,route,capacity))
            self.assertFalse(r["apply"])
            self.assertEqual(decide(vector(i),True,False)[1]["mode"],"hold")

    def test_invalid(self):
        for change in (lambda rows: rows.append(rows[3]),lambda rows: rows.pop(0),
                       lambda rows: rows[2]["metric"].update(unit="MiB"),
                       lambda rows: rows[1]["metric"].update(instance="other"),
                       lambda rows: rows[2].update(value=[0,"NaN"]),
                       lambda rows: rows[3].update(value=[0,"-1"]),
                       lambda rows: rows[4].update(value=[0,"2"])):
            rows=vector(0)
            change(rows)
            self.assertEqual(decide(rows,True,True)[1]["mode"],"hold")
