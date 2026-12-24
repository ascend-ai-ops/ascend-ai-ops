import copy
import unittest

from topology_evidence import REV,RUN,load,replay,summarize
from topology_review import audit,inspect,sequence
from proposal_replay import order


class Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load()
        cls.key = RUN+"-1"

    def test_replay(self):
        summary = summarize(replay(self.data))
        self.assertFalse(summary["release"])
        outcomes = summary["placements"]
        self.assertEqual(sum(r["windows"] for r in outcomes.values()),64)
        self.assertEqual(summary["fresh"],list("ABCD"))
        self.assertEqual(sum(r["false_clear"] for r in outcomes.values()),3)
        self.assertEqual(sum(r["false_stop"] for r in outcomes.values()),1)
        self.assertEqual([outcomes[k]["both"] for k in ("compact/shared","compact/apart",
                                                        "striped/shared","striped/apart")],[0,2,3,3])
        self.assertEqual([(s["good"],s["wrong"],s["protected_late"]) for s in summary["forecasts"].values()],
                         [(5,3,2),(3,2,2)])
        for method in summary["forecasts"].values():
            self.assertEqual(method["accepted"],method["wrong"]+method["good"])
            self.assertEqual(method["missed"]+method["good"],sum(r["both"] for r in outcomes.values()))

    def test_solo_is_not_a_second_co_run(self):
        d = copy.deepcopy(self.data["later"]["A"])
        t = d["samples"][1]
        self.assertEqual(sequence("A",True)[1][1],"solo")
        t["receipt"] = d["samples"][0]["receipt"]
        with self.assertRaisesRegex(ValueError,"extra workload"):
            audit(d,"A",REV,self.key,True,order())

    def test_changed_topology(self):
        d = copy.deepcopy(self.data["later"]["A"])
        d["masks"]["compact"] = d["masks"]["striped"]
        with self.assertRaisesRegex(ValueError,"experiment scope"):
            audit(d,"A",REV,self.key,True,order())

    def test_unpaired(self):
        d = copy.deepcopy(self.data["later"]["A"])
        d["samples"][0]["resident"]["runs"][0]["start"] += 1
        with self.assertRaisesRegex(ValueError,"unpaired training"):
            audit(d,"A",REV,self.key,True,order())

    def test_revised_forecast(self):
        ticket = copy.deepcopy(self.data["early"]["A"])
        ticket["proposal"]["compact"]["fifo"].clear()
        with self.assertRaisesRegex(ValueError,"prediction changed"):
            inspect(ticket,self.data["later"]["A"],"A",REV,self.key,order())
