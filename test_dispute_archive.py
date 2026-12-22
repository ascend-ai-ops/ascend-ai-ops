"""Offline evidence for the two jobs of the same controller run."""
import hashlib
import json
from pathlib import Path
import unittest

from dispute_review import audit as review_dispute
from order_review import audit as review_order


def read(name,digest):
    raw=Path(__file__).with_name("examples").joinpath(f"{name}-51193326642.json").read_bytes()
    if hashlib.sha256(raw).hexdigest()!=digest:
        raise ValueError("changed archive")
    return json.loads(raw)


class ArchiveTest(unittest.TestCase):
    def test_receipts(self):
        data=read("dispute","c54975d63a187d83e982ce51e8c3b57d5220c50f029385a2a0754009f798cde4")
        result=review_dispute(data,source_run="51185610691",
            source_digest="3fa3d75ac4e8e80e2b4a14d6bed91585024fcef1b924bcd26724b3d4b261d1a6")
        self.assertEqual([result[k]["net"] for k in ("revoked","applied","race")],[30,29,30])

    def test_actors(self):
        data=read("order","09b9926de39e336086b360a1d39a35e7afc85ca939e4bf5b37c582463cd6aacf")
        result=review_order(data,"a66484e38257374534a1e3fc9632b5517736a1ba","51193326642-1")
        self.assertEqual([result[k] for k in ("batches","outage_batches","failed_scrapes",
                          "alarms","late","training_units")],[163,24,4,8,0,4])
        self.assertEqual(result["billing"],["pending","pending","matched","matched"])
