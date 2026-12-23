from threading import Event
from unittest import TestCase
from urllib.error import HTTPError

from alarm_watch import Watch, WAIT_NS


class BoundedMonitor(TestCase):
    def setUp(self):
        self.watch = Watch()
        self.addCleanup(self.watch.close)

    def test_late_positive_cannot_change_decision(self):
        gate = Event()
        self.addCleanup(gate.set)
        def slow():
            gate.wait(3)
            return [1]
        row = self.watch.sample("first",slow)
        self.assertEqual(row["decision"],"timeout")
        self.assertGreaterEqual(row["at"]-row["due"],WAIT_NS)
        self.assertEqual(self.watch.sample("second",lambda: self.fail())["decision"],"busy")
        gate.set()
        late = self.watch.pending.result(timeout=2)
        self.assertGreater(late["end"],row["at"])
        self.assertEqual(row["decision"],"timeout")
        self.assertEqual(self.watch.sample("third",lambda: [0])["decision"],"missing")

    def test_errors_and_nonunique_sources(self):
        def down():
            raise HTTPError("local",502,"unavailable",{},None)
        for read,expected in [(down,"unavailable"),(lambda: [],"missing"),(lambda: [1,1],"missing"),
                              (lambda: [1],"responding")]:
            self.assertEqual(self.watch.sample("alarm",read)["decision"],expected)

    def test_internal_errors_are_not_classified_as_missing(self):
        with self.assertRaises(ValueError):
            self.watch.sample("alarm",lambda: int("not a sample"))


class OutageEvidence(TestCase):
    def test_two_interruptions(self):
        from test_order_dispatch import archive
        from outage_review import audit
        from copy import deepcopy
        data = archive("51406401589","f49dc6d28e8b1724735b054b380220123cca585b1d6ad93accb38904625958c5")
        def check(d):
            return audit(d,"9d8de83c87122017ece4ead6d0baf69cea7fe8ee","51406401589-1")
        result = check(data)
        self.assertTrue(result["all_within_budget"])
        self.assertEqual(result["including_monitor_ns"],[16527206,86636802,16357187,16076605])
        delayed = deepcopy(data)
        delayed["alarms"][1][5] += 180_000_000
        changed = check(delayed)
        self.assertLess(changed["dispatch_only_ns"][1],250_000_000)
        self.assertEqual(changed["alarm_ns"][1],266_636_802)
        self.assertEqual(changed["late"],2)
        self.assertFalse(changed["alarm_budget_met"])
        self.assertFalse(changed["all_within_budget"])
        for index,part,key,value in [
                (1,"primary","values",[1]),(2,"fault","pid",33),(1,"restart","action","start"),
                (2,"primary","status",200),(1,"fault","start",0)]:
            d = deepcopy(data)
            d["primary_checks"][index][part][key] = value
            with self.subTest(index=index,part=part),self.assertRaises(ValueError):
                check(d)


class StalledEvidence(TestCase):
    def test_traces_and_accounting(self):
        from outage_evidence import study
        result = study()
        self.assertEqual(result["synthetic_delay"]["late"],2)
        for report in result["trials"].values():
            self.assertEqual((report["old_units"],report["new_units"],report["meter_events"]),(2,2,6))
            self.assertEqual((report["alarms"],report["late"],report["duplicates_refused"]),(8,0,5))
            self.assertFalse(report["release"])

    def test_stall_requires_one_pending_query_and_fresh_readmission(self):
        from outage_evidence import load,summarize
        for path,value in [
            (["interruption","primary","values"],[0]),
            (["interruption","admitted_after_late"],True),
            (["interruption","restart","pid"],0),
            (["readings",1,"up"],[0]),
            (["primary_checks",2,"decision"],"responding"),
            (["primary_checks",1,"due"],0),
            (["admission",1],True),
            (["order","meter",4,"line","units"],2),
        ]:
            record = load("burst")
            target = record
            for k in path[:-1]:
                target = target[k]
            target[path[-1]] = value
            with self.subTest(path=path),self.assertRaises(ValueError):
                summarize("burst",record)
