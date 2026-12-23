from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch
from types import SimpleNamespace

from cut_review import fingerprint
from forecast_draw import predict
from forecast_review import RAY,check_forecast,compare,verdict
from learning_evidence import load
from proposal_replay import order


class Forecast(TestCase):
    def test_misjudging_an_order_cannot_promote(self):
        row = dict(solo=True,joint=True,met=True,protected_late=0)
        late = dict(row,met=False,protected_late=3,joint=False)
        self.assertEqual(verdict(dict(A=[row,late]))["action"],"retest-joint")
        for counterexample in (dict(late,joint=True),dict(row,joint=False)):
            r = verdict(dict(A=[row,late],B=[counterexample]))
            self.assertEqual(r["action"],"withhold")
            self.assertFalse(r["release"])
        self.assertEqual(verdict(dict(A=[late]))["action"],"withhold")

    def test_decision_must_precede_the_new_traffic(self):
        d = load()["samples"]["A"]
        d.update(ray=RAY,topology=dict(model="test",cores=2,threads=32),trials=d["trials"][:2])
        # This archived host met all requirements. Reproduce the advice without a checkout.
        api = SimpleNamespace(Contract=lambda **kw:SimpleNamespace(**kw),
                              scope=lambda c,h:fingerprint([vars(c),h]),
                              forecast=lambda *args:dict(candidate=True,reason="joint_fit",execution_authorized=False))
        stop = d["trials"][-1]["stop"]
        with patch("forecast_draw.time.monotonic_ns",return_value=stop+100):
            t = predict(d,order(),api)
        args = order(),d["rev"],d["key"],"A"
        check_forecast(t,*args)
        copy = deepcopy(t)
        copy["forecast"]["issued_ns"] = stop
        self.assertRaisesRegex(ValueError,"before evidence",check_forecast,copy,*args)
        copy = deepcopy(t)
        copy["forecast"]["arms"]["fifo"]["joint"]["candidate"] = False
        self.assertRaisesRegex(ValueError,"inconsistent forecast",check_forecast,copy,*args)
        t["early"]["topology"]["model"] = "other"
        self.assertRaisesRegex(ValueError,"invalid precommit",check_forecast,t,*args)

    def test_repeated_seed(self):
        samples = {g:dict(early=dict(host=g,seed=i)) for i,g in enumerate("ABCD")}
        targets = {g:dict(draws=[dict(seed=4),dict(seed=5)]) for g in samples}
        self.assertRaisesRegex(ValueError,"reused seed",compare,samples,targets,"rev","key")
