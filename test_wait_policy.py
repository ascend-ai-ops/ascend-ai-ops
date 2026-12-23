from copy import deepcopy
import json
from pathlib import Path
from unittest import TestCase

from wait_review import split,waits
from wait_control import measure


class WaitPolicy(TestCase):
    def test_observed_locks_bound_to_reservation(self):
        for mode in ("short","default"):
            row = measure(mode,1)
            trace = row["trace"]
            events = row["log"]["events"]
            self.assertEqual(len(waits(events,trace,mode)),1)
            for column,value in ((0,"invalid"),(1,"invalid"),(2,"claim"),(3,1),(4,0),(5,0),(6,-1)):
                changed = [list(trace[0])]
                changed[0][column] = value
                self.assertRaises(ValueError,waits,events,changed,mode)
            self.assertRaises(ValueError,waits,events,[],mode)

    def test_globally_reconciled_meter(self):
        d = json.loads(Path("examples/cut-51440248384.json").read_bytes())["packet"]["order"]
        chunks = deepcopy(d["meter_overlap"]["writer"]["chunks"])
        start = d["alarms"][1][4]
        parts = split(chunks,start)
        self.assertEqual(parts["total"],402596960)
        chunks[1]["start"] = chunks[0]["committed"]-1
        self.assertRaises(ValueError,split,chunks,start)

    def test_pair_and_previous_exceptions(self):
        from wait_evidence import replay
        summary = replay()
        self.assertTrue(summary["paired_gate"])
        self.assertEqual(summary["regressions"],[["B","protected"],["B","billing"]])
        self.assertEqual(len(summary["previous_misses"]),2)
        self.assertFalse(summary["release"])
