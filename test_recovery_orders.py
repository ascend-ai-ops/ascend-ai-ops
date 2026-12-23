import json
from pathlib import Path
import unittest

from recovery_orders import read, render, summarize


class Orders(unittest.TestCase):
    def test_operational_measures(self):
        run = "51334017815"
        row = summarize(run,read(run))
        self.assertEqual(row["source"],dict(units=3,checkpoints=3,retained=408288,debited=544384,
                                            received=412384,posted_after_recheck=0))
        self.assertEqual(row["store"]["received"],3*row["source"]["retained"])
        self.assertEqual((row["store"]["batches"],row["store"]["accepted"]),(3,1))
        self.assertEqual((row["placement"]["batches"],row["placement"]["accepted"]),(2,1))
        self.assertIsNone(row["store"]["recheck_ns"])
        self.assertFalse(row["release"])
        self.assertIn("未复查",render(row))

    def test_ledger_and_placement_must_agree(self):
        run = "51334017815"
        rows = read(run)
        changed = json.loads(rows["cost"])
        job = next(j for j in changed["jobs"] if j["name"]=="site1 / candidate")
        next(s for s in job["steps"] if s["number"]==8)["conclusion"]="success"
        with self.assertRaisesRegex(ValueError,"transfer mismatch"):
            summarize(run,dict(rows,cost=json.dumps(changed)))
        with self.assertRaises(ValueError):
            summarize(run,{k:v for k,v in rows.items() if k!="replacement"})
        with self.assertRaises(ValueError):
            summarize(run,dict(rows,another=rows["replacement"]))

    def test_no_missing_evidence(self):
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/"recovery-orders.json").write_text('{"fixture":{"journey":"bad"}}')
            (root/"journey-fixture.json").write_text("{}")
            with self.assertRaisesRegex(ValueError,"changed evidence"):
                read("fixture",root)

    def test_storage_repair_preserves_order(self):
        run = "51355796003"
        records = read(run)
        row = summarize(run,records)
        self.assertEqual(row["source"],summarize("51334017815",read("51334017815"))["source"])
        self.assertEqual(row["store"]["recheck_ns"],[788462,853604])
        self.assertEqual(row["store"]["accepted"],1)
        self.assertEqual(row["placement"]["screened"],1)
        self.assertEqual(row["placement"]["download_jobs"],1)
        self.assertFalse(row["release"])
        self.assertIn("0.79、0.85",render(row))
        changed = json.loads(records["version-check"])
        final, = [e for e in changed["trail"] if e["accepted"] and e["status"]==200]
        invalid, = [e for e in changed["trail"] if e["recheck"] and e["held"]]
        invalid["recheck"]["digests"] = final["recheck"]["digests"]
        with self.assertRaises(ValueError):
            summarize(run,dict(records,**{"version-check":json.dumps(changed)}))
        with self.assertRaises(ValueError):
            summarize(run,dict(records,**{"version-check":read("51334017815")["version-check"]}))
