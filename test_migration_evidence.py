from unittest import TestCase
from migration_evidence import LIVE,TRIALS,STEPS_HASH,study,downloads,read
from migration_review import review
from outage_review import audit


class ArchivedMigration(TestCase):
    def test_consistency(self):
        summary = study()
        self.assertEqual((summary["direct_step"],summary["rollback_step"],summary["local_updates"]),(3,4,4))
        self.assertFalse(summary["release"])
        self.assertEqual(summary["billing"],["pending","pending","matched","matched"])
        self.assertEqual(len(summary["experiments"][TRIALS[1][0]]["speed"]),6)

    def test_reject_receipt_or_rollback_substitution(self):
        run,sha,digest = LIVE
        for index,key,bad in [(0,"candidate",None),(0,"step",4),(0,"program","0"*64),
                              (0,"source","a"*64),(1,"committed_at",1),(1,"method","direct")]:
            d = read("state-"+run,digest)["order"]
            d["canary"][index][key] = bad
            with self.subTest(index=index,key=key),self.assertRaises(ValueError):
                audit(d,sha,run+"-1",stalled=True)

    def test_reject_unapproved_artifact_download(self):
        run,sha,digest = TRIALS[0]
        data = read("migration-"+run,digest)
        summary = review(data,sha,run+"-1")
        jobs = read("migration-downloads",STEPS_HASH)[run]
        jobs["c"]["steps"][0] = "success"
        with self.assertRaises(ValueError):
            downloads(summary,jobs)

    def test_mutated_measurements(self):
        run,sha,digest = TRIALS[1]
        for problem in ("timing","state","missing","negative"):
            reports = read("migration-"+run,digest)
            pair = reports["c"]["resumed"]["native"]["comparison"]
            if problem=="timing":
                pair["trials"][1]["elapsed"][1] = 0
            if problem=="state":
                pair["trials"][1]["rows"][2]["adam"] = "e"*64
            if problem=="missing":
                pair["trials"].pop()
            if problem=="negative":
                pair["denied"].pop("rate")
            with self.subTest(problem=problem),self.assertRaises(ValueError):
                review(reports,sha,run+"-1")
