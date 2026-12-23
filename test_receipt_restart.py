import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from closed_book import store
from fork_journal import backup,head
from meter_volume import Fenced
from receipt_restart import inputs,trial
from receipt_restart_review import audit
from receipt_authority import current,freeze,initialize,post,projection,sync


class ReceiptRestart(TestCase):
    def test_both_commit_boundaries(self):
        data = json.loads(json.dumps(trial()))
        out = audit(data)["cases"]
        self.assertEqual([out[c]["replacement_delta"] for c in ("before","after")],[1,0])
        self.assertEqual(out["before"]["total"],out["after"]["total"])
        row = data["after"]
        row["concurrent"] = [x for x in row["concurrent"] if isinstance(x,dict)]*2
        self.assertRaises(ValueError,audit,data)

    def test_different_incident_same_local_head(self):
        data = trial()
        data["before"]["recovered"] = data["after"]["recovered"]
        self.assertRaises(ValueError,audit,data)

    def test_recipient_behind_or_missing(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            receiver = root/"recipient"
            book,a,_,events = inputs()
            initialize(receiver,book,a,events)
            original = current(receiver,book)[0]
            ref = store(root)
            projection(ref,book)
            backup(receiver,root/"before")
            sync(ref,receiver,original,events[0])
            self.assertRaises(Fenced,freeze,receiver,original)
            self.assertRaises(Fenced,sync,ref,root/"before",original,events[0])
            self.assertRaises(Fenced,sync,ref,root/"missing",original)
            self.assertFalse((root/"missing").exists())

    def test_reject_unplanned_and_reordered_entries(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"recipient"
            book,a,_,events = inputs()
            initialize(path,book,a,events)
            state = current(path,book)[0]
            for message in (events[-1],events[1],dict(events[0],storage=2)):
                self.assertRaises(Fenced,post,path,state,head([]),message)
            self.assertEqual(current(path,book),(state,[]))

    def test_archive_and_repeated_faults(self):
        from receipt_evidence import replay
        self.assertFalse(replay()["release"])

    def test_common_rollback_still_forgets_a_committed_event(self):
        # Preserve the counterexample. Two accepted responses can escape the lab
        # if the recipient and all writer files are rewound to the same point.
        from closed_book import files
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            receiver = root/"recipient"
            book,a,_,events = inputs()
            initialize(receiver,book,a,events)
            grant = current(receiver,book)[0]
            ref = store(root)
            projection(ref,book)
            paths = (receiver,*files(ref))
            for f in paths:
                backup(f,f.with_suffix(".old"))
            first = sync(ref,receiver,grant,events[0])["receipt"]
            for f in paths:
                backup(f.with_suffix(".old"),f)
            second = sync(ref,receiver,grant,events[0])["receipt"]
            self.assertEqual([first["delta"],second["delta"]],[1,1])
            self.assertEqual(len(current(receiver,book)[1]),1)
