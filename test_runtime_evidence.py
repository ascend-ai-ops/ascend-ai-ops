from copy import deepcopy
from pathlib import Path
from unittest import TestCase

from irregular import audit,schedule
from pressure_archive import capture
from runtime_evidence import RUN,CLUSTER,cluster,runtime


class Evidence(TestCase):
    @classmethod
    def setUpClass(cls):
        _,cls.source,_,_,cls.result = capture(RUN,"irregular")
        cls.work = list(schedule(cls.source["seed"]))

    def test_cluster(self):
        raw = Path(__file__).with_name("examples").joinpath("cpu-report-"+CLUSTER+".json").read_bytes()
        self.assertEqual(sum(v["caller"]["n"] for v in cluster(raw).values()),26)
        with self.assertRaises(ValueError):
            cluster(raw+b" ")

    def test_accounting(self):
        report = self.result
        self.assertEqual(report["billable"],144*64)
        self.assertEqual(report["recovered"],report["retries"])
        self.assertEqual(report["totals"]["updates"],144*12)
        self.assertTrue(all(x["status"]=="reject" and not x["release"] for x in report["reviews"].values()))
        summary = runtime(self.source,report)
        self.assertEqual(len(summary["profiles"]),24)
        self.assertEqual(summary["durations_ns"]["submit"]["n"],report["totals"]["calls"])

    def test_invalid_evidence(self):
        original = self.source["records"][0]
        for field in ("clock","counter","hint","priority","release"):
            r = deepcopy(original)
            event = r["events"][15]
            if field=="clock":
                event["submitted"] = event["rpc"]-1
            elif field=="counter":
                r["samples"][1][1] = r["samples"][0][1]-1
            elif field=="hint":
                event["notice"] += 1
            elif field=="priority":
                event["priority"] = True
            else:
                event["until"] = r["begin"]
            with self.subTest(field=field),self.assertRaises(ValueError):
                audit(self.work[0],r)
