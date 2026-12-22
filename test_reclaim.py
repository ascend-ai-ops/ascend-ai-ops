import unittest
from reclaim_review import released


class ReleaseTest(unittest.TestCase):
    def test_two_independent_signals(self):
        sample = dict(owner="55",elapsed_ns=5,alive=False,cpu=1)
        self.assertFalse(released("55",[]))
        for state in (dict(cpu=0),dict(alive=True),dict(cpu=0,alive=True)):
            self.assertFalse(released("55",[dict(sample,**state)]))
        self.assertTrue(released("55",[dict(sample,elapsed_ns=1,cpu=0),sample]))
        for state in (dict(owner="56"),dict(elapsed_ns=-1),dict(cpu=2),dict(alive=None)):
            with self.assertRaises(ValueError):
                released("55",[dict(sample,**state)])
        with self.assertRaises(ValueError):
            released("55",[sample,sample])

class RetainedExitTest(unittest.TestCase):
    def setUp(self):
        import hashlib
        import json
        from pathlib import Path
        self.run = "51050542272"
        self.commit = "dde3d879cc09c21ad5f731710797ef3e0a8dcb5e"
        raw = (Path(__file__).parent / "examples" / f"reclaim-{self.run}.json").read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), "4b509936c3a90289447cf68046d09b14e2ba1280aea9fca2a572b2e0ab8b9e3f")
        self.data = json.loads(raw)

    def test_handover(self):
        from reclaim_review import audit
        summary = audit(self.data, self.commit)
        self.assertEqual({k:v["restored"] for k,v in summary.items()},dict(stop=2,crash=2,lost=3))
        for row in self.data["runs"]:
            for field in ("old_exit","new_exit"):
                polls = row[field]["polls"]
                last = polls.pop()
                with self.assertRaises(ValueError):
                    audit(self.data, self.commit)
                polls.append(last)
            row["durable"] += 1
            with self.assertRaises(ValueError):
                audit(self.data, self.commit)
            row["durable"] -= 1

    def test_late_meter(self):
        from dataclasses import replace
        from lease_bill import Line, settle_reclaim
        for row in self.data["runs"]:
            case = row["case"]
            old, new = row["owners"]
            def settle(lines):
                return settle_reclaim(self.data, self.commit, self.run, case, lines)
            # The invoice feed initially assumes every interrupted step was lost.
            lines = [Line(f"item-{n}", "blue", "train-1", f"{self.run}/{case}", n,
                          old if n <= 2 else new, 1) for n in range(1,5)]
            self.assertEqual(settle(lines), "pending" if case == "lost" else "matched")
            self.assertEqual(settle(lines[:-1]), "pending")
            self.assertEqual(settle([replace(lines[0],run=self.run)]), "invalid")
            extra = replace(lines[2], event="old-meter", owner=old)
            self.assertEqual(settle(lines+[extra]), "pending")
            wrong = lines[2] if case=="lost" else extra
            correction = replace(wrong, event="credit", reverses=wrong.event, units=-1)
            self.assertEqual(settle(lines+[correction,extra]*2), "matched")

    def test_either_signal_alone_would_admit_early(self):
        # Require the counterexamples in this retained run only. Fresh runs
        # are not required to have the same scheduling order.
        for row in self.data["runs"]:
            samples = row["old_exit"]["polls"]
            early = [(x["alive"],x["cpu"]) for x in samples[:-1]]
            self.assertIn((False,0) if row["case"]=="crash" else (True,1), early)
            self.assertFalse(released(row["owners"][0],samples[:-1]))
