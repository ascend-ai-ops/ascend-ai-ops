import unittest

from returned_slot_evidence import REV,RUN,load,replay
from returned_slot_review import audit


class ReturnedSlot(unittest.TestCase):
    def test_meter_and_trial(self):
        reports = replay(load())
        for result in reports.values():
            self.assertEqual((result["charged"],result["trial_steps"],result["alarm_late"]),(4,80,0))
            self.assertEqual(result["billing"],["pending","pending","matched","matched"])
            self.assertFalse(result["release"])

    def test_deny_mutations(self):
        for field,mutate in [
            ("after",lambda x:x["after"].pop()),
            ("returned",lambda x:x["returned"].update(training=[0])),
            ("late",lambda x:x["late"].update(state="claimed")),
            ("replay",lambda x:x["duplicate"]["evaluation"].update(version=33)),
            ("clock",lambda x:x["worker"].update(expires=x["withdraw"])),
            ("steps",lambda x:x["slices"][2]["steps"].pop()),
            ("scope",lambda x:x["scope"].__setitem__(3,6)),
        ]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                d = load()["order-A"]
                mutate(d["slot_trial"])
                audit(d,REV,RUN+"-1","A")
