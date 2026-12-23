from copy import deepcopy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from recovery_profile import screen
from screening_review import candidate_check


class Stopping(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).with_name("examples")/"journey-51321754395.json"
        self.target = json.loads(path.read_bytes())["replay_cpu"]
        self.rows = self.target["calibration"]

    def run_probe(self,rows,n):
        actions = []
        def train(policy):
            actions.append(True)
            if len(actions)>n:
                raise AssertionError("extra update")
        identity = {k:v for k,v in self.target.items() if k!="calibration"}
        with patch.dict(sys.modules,{"lease_worker":SimpleNamespace(initial=object,train=train)}), \
             patch("recovery_profile.observation",side_effect=rows), \
             patch("recovery_profile.process_time_ns",side_effect=range(10)), \
             patch("recovery_profile.monotonic_ns",side_effect=range(10)):
            evidence = screen(self.target,identity)
        self.assertEqual(len(actions),n)
        return dict(evidence,container_ns=100)

    def test_stop_at_each_first_contradiction(self):
        for n in range(1,5):
            for field in ("rng","adam","reference"):
                rows = deepcopy(self.rows)
                if field=="reference":
                    rows[n-1][field]["digest"]="0"*64
                else:
                    rows[n-1][field]="0"*64
                result = self.run_probe(rows,n)
                self.assertFalse(result["eligible"])
                self.assertEqual(candidate_check(self.rows,result)["first_mismatch"],n)
        result = self.run_probe(self.rows,4)
        self.assertTrue(result["eligible"])
        self.assertIsNone(candidate_check(self.rows,result)["first_mismatch"])

    def test_truncated_stale_or_invalid_evidence(self):
        for fault in ("truncated","overrun","malformed","time","container"):
            with self.subTest(fault=fault):
                probe = self.run_probe(self.rows,4)
                rows = probe["cpu"]["calibration"]
                if fault=="truncated":
                    rows.pop()
                    probe["elapsed"].pop()
                elif fault=="overrun":
                    rows[0] = dict(rows[0],adam="0"*64)
                elif fault=="malformed":
                    rows[-1] = dict(rows[-1],adam="bad")
                elif fault=="time":
                    probe["elapsed"][2][0]=1
                else:
                    probe["container_ns"]=1
                with self.assertRaises(ValueError):
                    candidate_check(self.rows,probe)
