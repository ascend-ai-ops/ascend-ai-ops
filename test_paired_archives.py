from unittest import TestCase

from paired_archives import load,replay,table
from query_work import report


class Archives(TestCase):
    def test_control_draws(self):
        data = load("cross")
        r = replay("cross",data)
        rows = table(r)
        self.assertEqual(rows["decoder/torch"]["fifo"]["timely"],480)
        self.assertEqual(rows["decoder/ort"]["protected"]["protected"],144)
        self.assertEqual(sum(c["full"] for row in rows.values() for c in row.values()),32)
        self.assertFalse(r["release"])
        data["samples"]["A"]["runs"][0]["work_ns"][0] += 1
        self.assertRaises(ValueError,replay,"cross",data)

    def test_arithmetic(self):
        r = report()
        self.assertEqual(r["full"]["mac_per_call"],1_240_064)
        self.assertEqual(r["last"]["mac_per_call"],373_760)
        self.assertEqual(r["last"]["mac"]["kv"],5*16*2*32**2)
        for row in r.values():
            self.assertEqual(row["required_flop_per_s"],row["burst_flop"]*50)

    def test_query_draws(self):
        data = load("query")
        r = replay("query",data)
        self.assertEqual(r["summary"]["ort"]["wins"],9)
        self.assertEqual(r["summary"]["torch"]["wins"],0)
        self.assertEqual(sum(v["timely"] for v in table(r)["last/ort"].values()),2653)
        self.assertFalse(r["release"])
        data["samples"]["B"]["commands"]["last/ort"][0] = [7,7]
        self.assertRaises(ValueError,replay,"query",data)

    def test_separate_cluster(self):
        from ray_query_receipt import read
        r = read()
        self.assertEqual(r["runtime"]["requests"],832)
        self.assertEqual(r["test"],32)

    def test_cadence(self):
        import cadence_evidence as c
        from quota_cadence_review import compare
        data = c.load()
        report = c.replay(data)
        self.assertFalse(report["release"])
        self.assertEqual(report["wins"],0)
        self.assertEqual(report["veto"],{"deadline":16,"service":9})
        tampered = data["samples"]["A"]["trials"][0]["receipt"]
        tampered["quota"] = "1000 1000"
        self.assertRaises(ValueError,c.replay,data)
        self.assertRaises(ValueError,compare,data["samples"],data["rev"],data["key"])
