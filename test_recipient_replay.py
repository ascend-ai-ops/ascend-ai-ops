from copy import deepcopy
import json
from pathlib import Path
from unittest import TestCase
from recipient_review import audit
from recipient_watch import replay,FIRST,FIELDS


class RecipientReplay(TestCase):
    def test_recovery(self):
        summary = replay()
        self.assertEqual((summary["posted"],summary["cancelled"],summary["duplicate_units"]),(5,1,0))

    def test_corruption(self):
        run,commit,_ = FIRST
        raw = json.loads(Path(__file__).with_name("examples").joinpath("recipient-flow-"+run+".json").read_bytes())
        for section,mutate in (("blind",lambda r:r["results"].__setitem__(0,"posted")),
                               ("review",lambda r:r["votes"].__setitem__(0,"approved")),
                               ("second",lambda r:r["rows"].clear()),
                               ("duplicate",lambda r:r["state"]["units"].pop()),
                               ("late",lambda r:r.update(outcome="approved"))):
            data = deepcopy(raw)
            mutate(data[section])
            with self.subTest(section=section),self.assertRaises(ValueError):
                audit(data,commit,run)

    def test_board(self):
        board = json.loads(Path(__file__).with_name("observability").joinpath("recipient.json").read_bytes())
        self.assertEqual(len(board["panels"]),len(FIELDS))
        for i,(panel,key) in enumerate(zip(board["panels"],FIELDS),1):
            self.assertEqual(panel["id"],i)
            self.assertIn('kind="w_'+key+'"',panel["targets"][0]["expr"])

    def test_dispute_survives_monitor_outage(self):
        from recipient_watch import archive,verify
        data,sizes = archive()
        self.assertEqual(sizes,[12,12,11,12,12,12,12,12,12,12,0,12])
        data["handoff-trace"][-1]["alerts"].clear()
        with self.assertRaises(ValueError):
            verify(data["handoff-trace"])
