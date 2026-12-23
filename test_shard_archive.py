import unittest
from lease_questions import evidence, study, REVISION
from shard_review import audit


class TransferTests(unittest.TestCase):
    def test_exercise(self):
        result = audit(evidence(), REVISION)
        self.assertEqual((result["computed"], result["effective"]), (7, 6))

    def test_corrupt(self):
        for key, change in (
            ("trace", lambda rows: rows.pop(2)),
            ("trace", lambda rows: rows[4].__setitem__(2, 1)),
            ("manifests", lambda rows: rows[1].update(epoch=1)),
            ("manifests", lambda rows: rows[3].update(root=rows[0]["root"])),
            ("attempts", lambda rows: rows[1].__setitem__(-1, 4)),
            ("attempts", lambda rows: rows[2].__setitem__(2, 1)),
            ("peer", lambda row: row.__setitem__(1, True)),
            ("leases", lambda rows: rows.pop()),
            ("restored", lambda row: row.update(version=6)),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                data = evidence()
                change(data[key])
                audit(data, REVISION)

    def test_question_generation(self):
        result = study()
        self.assertEqual(result["first"]["ambiguous_pairs"], 1)
        self.assertEqual(result["first"]["candidate"], ["payload_match","unfrozen","same_epoch"])
        self.assertEqual(result["gap"]["ambiguous_pairs"], 3)
        self.assertIsNone(result["gap"]["candidate"])
        self.assertEqual(result["extended"]["candidate"][3:], ["same_owner","open","before_deadline"])
        self.assertEqual(result["held_size"], 9)
        self.assertEqual(result["before"], dict(false_accept=3,false_reject=0))
        self.assertEqual(result["after"], dict(false_accept=0,false_reject=0))
        self.assertFalse(result["release"])
