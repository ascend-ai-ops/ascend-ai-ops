from copy import deepcopy
import unittest

from delivery_pressure import select,THRESHOLD
from pressure_archive import capture,TEST
from pressure_retest import TRIAL,blocks,retest_contract,derive


class Retest(unittest.TestCase):
    def test_paired_order_and_interventions(self):
        plan = derive(capture(TEST,"confirmed")[1])
        seal = retest_contract("test","11",plan)
        for seed in (1,1234567):
            rows = list(blocks(seed,seal))
            self.assertEqual(len(rows),144)
            seen = {}
            for pos in range(0,len(rows),4):
                group = rows[pos:pos+4]
                head = group[0]
                self.assertTrue(all(dict(r,mode=None)==dict(head,mode=None) for r in group))
                self.assertEqual({r["mode"] for r in group},set(TRIAL))
                self.assertEqual(head["ms"]==0,head["stratum"].endswith("_clear"))
                key = (head["stratum"],head["repeat"])
                seen.setdefault(key,{})[head["reverse"]] = [r["mode"] for r in group]
            self.assertEqual(len(seen),18)
            for pair in seen.values():
                self.assertEqual(pair[False],pair[True][::-1])
        changed = deepcopy(plan)
        changed["experiments"][0]["case"]["train"] += 1
        with self.assertRaisesRegex(ValueError,"wrong investigation"):
            retest_contract("test","11",changed)

    def test_secondary_capacity(self):
        self.assertFalse(select("borrow",17,THRESHOLD-1))
        self.assertTrue(select("borrow",17,THRESHOLD))
        self.assertFalse(select("borrow",17,THRESHOLD,True))
        self.assertTrue(select("borrow",16,THRESHOLD,True))
        self.assertFalse(select("adaptive",17,THRESHOLD))
