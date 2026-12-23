import unittest
from observability.paths import sample, decode, History, CASES, TARGET


def vector(index):
    rows = [("up",{},int(CASES[index][0]!="offline"))]
    if CASES[index][0]!="offline":
        rows.extend(sample(index))
    return [dict(metric=dict(TARGET,__name__=name,**labels),value=[0,str(v)]) for name,labels,v in rows]


class PathSignals(unittest.TestCase):
    def test_modes(self):
        history = History(lambda: i)
        for i,(case,mode,route,capacity) in enumerate(CASES):
            frame,_ = decode(vector(i))
            r = history.observe(vector(i),True)
            self.assertEqual(frame,None if case=="offline" else i)
            self.assertEqual((r["mode"],r.get("path"),r.get("streams")), (mode,route,capacity))
            self.assertFalse(r["apply"])
            self.assertEqual(History().observe(vector(i),False)["mode"],"hold")

    def test_invalid(self):
        for change in (lambda rows: rows.append(rows[3]),lambda rows: rows.pop(0),
                       lambda rows: rows[2]["metric"].update(unit="MiB"),
                       lambda rows: rows[1]["metric"].update(instance="other"),
                       lambda rows: rows[2].update(value=[0,"NaN"]),
                       lambda rows: rows[3].update(value=[0,"-1"]),
                       lambda rows: rows[4].update(value=[0,"2"])):
            rows=vector(0)
            change(rows)
            self.assertEqual(History().observe(rows,True)["mode"],"hold")

    def test_freshness_and_capacity(self):
        for case in ("replay","gap","slow","changed","unauthorized","lost","steady"):
            with self.subTest(case=case):
                now = 100
                history = History(lambda: now)
                history.observe(vector(0),case!="unauthorized")
                if case=="lost":
                    history.observe([],True)
                rows = vector(1)
                if case=="changed":
                    rows[2]["value"][1]="5"
                if case in ("replay","gap"):
                    rows[1]["value"][1]="0" if case=="replay" else "2"
                now += 6 if case=="slow" else 1
                expected = {"steady":"lab-candidate","replay":"hold"}.get(case,"schedule")
                self.assertEqual(history.observe(rows,True)["mode"],expected)

    def test_shadow_review(self):
        from path_review import review
        history = History(lambda: i)
        events = []
        for i,(case,*_) in enumerate(CASES):
            rows = vector(i)
            events.append(dict(case=case,rows=rows,decision=history.observe(rows,True),
                               time_ns=(i+1)*10**9,series=[1,0,0,0] if i==8 else [1,7,7,6 if i==7 else 7]))
        data=dict(commit="test",events=events,release=False)
        self.assertEqual(review(data,"test")["held"],6)
        for field, bad in (("decision",events[1]["decision"]),("series",[1,7,7,6]),
                           ("rows",events[1]["rows"]),("time_ns",0)):
            original=events[4][field]
            events[4][field]=bad
            with self.assertRaises(ValueError):
                review(data,"test")
            events[4][field]=original
