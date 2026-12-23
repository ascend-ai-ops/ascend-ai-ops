from copy import deepcopy
from unittest import TestCase

from inflight_evidence import FIRST,PAIR,check_pair,load,study
from inflight_review import audit


class JointOrderTest(TestCase):
    def test_replay_all_orders(self):
        result = study()
        self.assertFalse(result["release"])
        for trial in result["pairs"]:
            for method,report in trial["methods"].items():
                self.assertEqual(report["margin_ns"]<0,method=="inline")
                self.assertEqual(report["late"],2 if method=="inline" else 0)
                self.assertEqual(report["restarted_pair_ns"],sum(report["stages_ns"].values()))
                self.assertEqual(report["training_units"],4)
                self.assertFalse(report["duplicate_training_charged"])
                self.assertFalse(report["release"])

    def test_failures_in_both_order_formats(self):
        for trial,mode in ((FIRST,None),(PAIR["parallel"],"parallel")):
            original,_ = load(trial,mode)
            for keys,value in [
                (("attempt","owner"),"unassigned"),(("attempt","digest"),"changed"),
                (("attempt","status"),"committed"),(("projection","exit"),0),
                (("resend",),"held"),(("replay",),"applied"),(("late",),"held"),
                (("stale_ticket",),"confirmed"),(("record",0,3),"open"),
                (("scope",1),"west"),(("unlock",),original["inflight"]["locked"])]:
                with self.subTest(mode=mode,keys=keys):
                    data = deepcopy(original)
                    dest = data["inflight"]
                    for key in keys[:-1]:
                        dest = dest[key]
                    dest[keys[-1]] = value
                    with self.assertRaises(ValueError):
                        audit(data,trial[1],trial[0]+"-1",mode)

    def test_cannot_relabel_waiting_as_fast_service(self):
        data,_ = load(PAIR["inline"],"inline")
        number,commit,_ = PAIR["inline"]
        for method in (None,"parallel"):
            with self.assertRaises(ValueError):
                audit(data,commit,number+"-1",method)
        for dest,key,bad in [(data["inflight"],"arrival",data["primary_checks"][1]["due"]),
                             (data["inflight"]["intake"],"busy",1),
                             (data["inflight"]["reader"],"row",[3,"new"])]:
            old,dest[key] = dest[key],bad
            with self.assertRaises(ValueError):
                audit(data,commit,number+"-1","inline")
            dest[key] = old

    def test_digest_and_mode_binding(self):
        with self.assertRaises(ValueError):
            check_pair(dict(PAIR,parallel=PAIR["inline"]))
        with self.assertRaises(ValueError):
            load((*FIRST[:2],"0"*64))
