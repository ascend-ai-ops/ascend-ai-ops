from hashlib import sha256
import json
from pathlib import Path
import unittest
from confluence_review import audit

BASE = "2079fda85487b7fb74d9389381a6dfb045027f7d"


def original():
    raw = Path(__file__).with_name("examples").joinpath("confluence-51279660144.json").read_bytes()
    if sha256(raw).hexdigest()!="4d6db12ae3bf592ef678e535a576ce07feb4838a9b22dc7d3d893db23a3c803d":
        raise ValueError("archive changed")
    return json.loads(raw)


class LiveComparison(unittest.TestCase):
    def test_baseline(self):
        result = audit(original(),BASE)
        self.assertTrue(result["protected_met"])
        self.assertFalse(result["release"])
        self.assertEqual(result["results"]["fifo"]["alarm_late"],10)
        for arm in result["results"].values():
            self.assertEqual((arm["attempts"],arm["charged"]),(4,2))

    def test_counterexamples(self):
        for key in ("meter","arrival","priority","stale","hold","replica","api","transfer","resume","release"):
            with self.subTest(case=key),self.assertRaises(ValueError):
                data = original()
                trial = data["trials"][1]
                events = trial["events"]
                if key=="meter":
                    trial["meter"].pop(2)
                if key=="arrival":
                    events[0]["link"]["arrival"]+=500_000_000
                if key=="priority":
                    events[3]["link"]["packets"].reverse()
                if key=="stale":
                    trial["retries"][0]="committed"
                if key=="hold":
                    events[6]["compute"]=events[0]["compute"]
                if key=="replica":
                    events[3]["link"]["digest"]="0"*64
                if key=="api":
                    trial["api"].pop(10)
                if key=="transfer":
                    trial["frames"]["events"][4]["decision"]["path"]="west"
                if key=="resume":
                    trial["restored"]["version"]=2
                if key=="release":
                    data["release"]=True
                audit(data,BASE)


class RateChange(unittest.TestCase):
    def load(self):
        raw = Path(__file__).with_name("examples").joinpath("confluence-51280498543.json").read_bytes()
        self.assertEqual(sha256(raw).hexdigest(),"37981a9f0e17ae8ea812086a10498bb775623f076ae42946c21e39095dd46050")
        return json.loads(raw)

    def test_reverse(self):
        from queue_questions import PAIRED,study
        result = audit(self.load(),PAIRED)
        self.assertTrue(result["protected_met"])
        for pair in ("0","1"):
            self.assertEqual(result["results"][pair+"-priority"]["late_frames"],[2,3])
        finding = study()
        self.assertEqual(finding["updated"]["candidate"],["can_interrupt_queue","packet_budget"])
        self.assertEqual(finding["before"]["false_accept"],2)
        self.assertEqual(finding["after"],dict(false_accept=0,false_reject=0))
        self.assertFalse(finding["release"])

    def test_budget(self):
        from queue_questions import PAIRED
        for case in ("rate","order","clock","quantum","pair"):
            with self.subTest(case=case),self.assertRaises(ValueError):
                data=self.load()
                trial=data["trials"][0]
                if case=="rate":
                    trial["events"][2]["service_ns"]=0
                if case=="clock":
                    trial["events"][2]["link"]["packets"][0][3]-=50_000_000
                if case=="quantum":
                    trial["events"][2]["link"]["packets"][0][1]=16384
                if case=="pair":
                    trial["events"][5]["service_ns"]+=1_000_000
                if case=="order":
                    data["trials"].reverse()
                audit(data,PAIRED)
