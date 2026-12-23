from copy import deepcopy
from unittest import TestCase

from order_compat import compare
from outage_states import archive,study


def flip(digest):
    return ("0" if digest[0]!="0" else "1")+digest[1:]


class OrderCalibration(TestCase):
    def test_archived_pair(self):
        result = study()
        self.assertEqual(result["calibration"]["local_steps"],4)
        self.assertEqual(result["matched"],"matched")
        self.assertEqual(result["calibration"]["calibration"],"hold")
        self.assertEqual(result["calibration"]["differences"],dict(adam=[1,2,3,4],reference=[1,2,3,4]))
        self.assertEqual(result["model_differences"],dict(digest=[1,2,3,4],expected_reward=[4]))
        self.assertFalse(result["calibration"]["transferred"])
        self.assertFalse(result["release"])

    def test_readback_is_required_even_if_final_policy_is_correct(self):
        for key in ("adam","rng","digest"):
            data,candidate = archive()
            row = data["state_audit"]["committed"][1]
            target = row if key=="digest" else row["state"]
            target[key] = flip(target[key])
            with self.subTest(key=key),self.assertRaises(ValueError):
                compare(data,candidate)

    def test_distinct_machine_and_exact_binding(self):
        for key in ("boot","run","revision","source"):
            data,candidate = archive()
            if key=="boot":
                candidate[key] = data["state_audit"]["machine"][key]
            elif key=="source":
                candidate[key]["cpu_harness.py"] = flip(candidate[key]["cpu_harness.py"])
            else:
                candidate[key] += "-stale"
            with self.subTest(key=key),self.assertRaises(ValueError):
                compare(data,candidate)

    def test_both_machines_using_unapproved_program(self):
        data,candidate = archive()
        for machine in (candidate,data["state_audit"]["machine"]):
            machine["source"]["cpu_sequence.py"] = flip(machine["source"]["cpu_sequence.py"])
        with self.assertRaises(ValueError):
            compare(data,candidate)

    def test_same_final_score_with_different_intermediate_state(self):
        data,candidate = archive()
        candidate["baseline"] = deepcopy(data["state_audit"]["machine"]["baseline"])
        self.assertEqual(compare(data,candidate)["calibration"],"match")
        for part in ("adam","rng"):
            changed = deepcopy(candidate)
            row = changed["baseline"][1]
            row[part] = flip(row[part])
            decision = compare(data,changed)
            self.assertEqual(decision["differences"],{part:[2]})
            self.assertEqual(decision["calibration"],"hold")
            self.assertFalse(decision["release"])
