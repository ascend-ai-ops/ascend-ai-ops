from unittest import TestCase

from reentry_review import clocks
from order_planning import stable


class Return(TestCase):
    def test_inflight_is_not_a_new_start(self):
        steps = [[i*10,i*10+9] for i in range(1,6)]
        row = dict(held=dict(end=1),arrival=50,submitted=52,stop=54,
                   slice=dict(steps=steps,seen=61))
        x = clocks(row,"update")
        self.assertEqual((x["after_stop"],x["finished_after_stop"]),(0,1))
        with self.assertRaises(ValueError):
            clocks(row,"slice")
        row["stop"] = 49
        with self.assertRaises(ValueError):
            clocks(row,"update")

    def test_epoch_cannot_be_reused(self):
        points = [dict(at=i,failed=2,epoch=[i],up=[1],training=[1],online=[0],free=[2,1,0]) for i in (9,10)]
        self.assertTrue(stable(points,11,start_epoch=9))
        self.assertFalse(stable(points,11))
        points[0]["training"] = [0]
        self.assertFalse(stable(points,11,start_epoch=9))
