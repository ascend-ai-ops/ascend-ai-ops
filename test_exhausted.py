from copy import deepcopy
from hashlib import sha256
import json
import unittest

from exhausted_review import build, render
from test_reader_order import COMMIT, EVIDENCE, RUN
from test_recovery_site import archive


class Denied(unittest.TestCase):
    def setUp(self):
        source = json.loads(archive(*EVIDENCE[0]))
        report,*self.sites = [json.loads(archive(*item)) for item in EVIDENCE[1:-1]]
        source["placement_mode"] = "ordinary"
        self.source = source
        self.origin = report["origin"]
        self.effects = ["skipped/skipped/skipped"]*3
        # Extend the prior two rejected sites with a fourth-step-only mismatch.
        last = self.sites[-1]
        last["eligible"] = False
        last["cpu"]["calibration"][-1]["adam"] = "0"*64
        self.bind()

    def bind(self):
        self.raw = json.dumps(self.source).encode()
        self.anchor = sha256(self.raw).hexdigest()
        for site in self.sites:
            site.update(anchor=self.anchor,requested_shift=None)

    def inspect(self):
        return build(self.raw,self.sites,COMMIT,RUN,self.anchor,self.origin,"31",self.effects,"ordinary")

    def test_complete_rejections(self):
        c = self.inspect()
        self.assertEqual(c["reasons"][-1]["changed"],["adam"])
        self.assertEqual(c["case_id"],self.inspect()["case_id"])
        self.assertEqual(c["source"]["units"],3)
        self.assertEqual((c["accepted_batches"],c["additional_units"],c["automatic_sites_left"]),(0,0,0))
        self.assertIn("迁移暂停",render(c))
        self.assertFalse(c["release"])

    def test_cannot_hide_outcome(self):
        for effect in ("success/skipped/skipped","skipped/failure/skipped","","skipped/skipped/success"):
            with self.subTest(effect=effect),self.assertRaisesRegex(ValueError,"transfer"):
                self.effects[1] = effect
                self.inspect()

    def test_incomplete_or_mismatched_evidence(self):
        for fault in ("missing","valid","foreign","verdict","boot","shift","stale","reordered"):
            with self.subTest(fault=fault):
                other = deepcopy(self.sites)
                if fault=="missing":
                    self.sites.pop()
                elif fault=="valid":
                    self.sites[-1]["cpu"]["calibration"] = self.source["replay_cpu"]["calibration"]
                elif fault=="foreign":
                    self.sites[0]["anchor"]="f"*64
                elif fault=="verdict":
                    self.sites[0]["eligible"]=True
                elif fault=="boot":
                    self.sites[-1]["site"]=self.origin
                elif fault=="shift":
                    self.sites[0]["requested_shift"]=1
                elif fault=="stale":
                    self.sites[-1]["site"]=self.sites[0]["site"]
                else:
                    self.sites.reverse()
                with self.assertRaises(ValueError):
                    self.inspect()
                self.sites = other


class OrdinaryPlacement(unittest.TestCase):
    def test_compatible_site_needs_no_intervention(self):
        from recovery_review import selection
        source,report,*sites = [json.loads(archive(*item)) for item in EVIDENCE[:-1]]
        source["placement_mode"] = "ordinary"
        report["anchor"] = sha256(json.dumps(source).encode()).hexdigest()
        for site in sites:
            site.update(anchor=report["anchor"],requested_shift=None)
        selection(source,report,sites)
        for slot,shift in enumerate((1,2,4)):
            altered = deepcopy(sites)
            altered[slot]["requested_shift"] = shift
            with self.subTest(slot=slot),self.assertRaisesRegex(ValueError,"intervention"):
                selection(source,report,altered)
