import json
from pathlib import Path
import unittest

from burst_review import audit
from link_proposal import seal,SOURCE
from link_held_review import verify_seal


def load():
    return json.loads(Path(__file__).with_name("examples").joinpath("burst-51283840305.json").read_bytes())


class TransferRecords(unittest.TestCase):
    def test_burst(self):
        result = audit(load(),SOURCE)
        self.assertEqual(result["met_both"],["small","capped","separate"])
        self.assertEqual(sum(r["alarm_late"] for r in result["results"].values()),50)
        self.assertEqual([row["data_packets"] for row in result["results"].values()],
                         [170,80,110,80,80,110,80,170])
        self.assertFalse(result["release"])

    def test_anomalies(self):
        for case in ("missing","ack","priority","release","late","probe","lane","capture","trials","schedule"):
            with self.subTest(case=case),self.assertRaises(ValueError):
                data = load()
                row = data["trials"][2]
                link = row["events"][3]["link"]
                if case=="missing":
                    link["alarms"].pop(1)
                if case=="ack":
                    link["received"][0][2]-=300_000_000
                if case=="priority":
                    link["alarms"][1][1]=link["arrival"]
                if case=="release":
                    data["release"]=True
                if case=="late":
                    link["alarms"][1][0]+=1
                if case=="probe":
                    link["alarms"][0][3][3]+=1
                if case=="lane":
                    data["trials"][3]["events"][0]["link"]["aux"].clear()
                if case=="capture":
                    link["packets"][0][1]=16384
                if case=="trials":
                    data["trials"].reverse()
                if case=="schedule":
                    row["events"][8]["scenario"][1]=10
                audit(data,SOURCE)

    def test_methods(self):
        plan = dict(seal(),run="test",commit="test")
        verify_seal(plan,"test","test")
        self.assertEqual([v["envelope"] for v in plan["sites"].values()],["feedback","small","small"])
        self.assertEqual({v["historical"] for v in plan["sites"].values()},{"capped"})
        plan["sites"]["edge"]["envelope"]="separate"
        with self.assertRaises(ValueError):
            verify_seal(plan,"test","test")
