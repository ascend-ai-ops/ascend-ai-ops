"""Move the competing transaction ahead of reservation or claim on a fresh journal."""
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic_ns as now
from unittest import TestCase
from uuid import uuid4

from alarm_journal import Dispatch,PAIR,create,read
from meter_overlap import Meter,model_sample


class EarlierWrite(TestCase):
    def test_reservation_and_claim_during_actual_transaction(self):
        for phase in ("reserve","claim"):
            for layout in ("shared","separate","sliced"):
                with self.subTest(phase=phase,layout=layout), TemporaryDirectory() as tmp:
                    self.trial(Path(tmp)/"alarms.db",phase,layout)

    def trial(self,path,phase,layout):
        scope = ["blue","train-1","shift-"+phase+"-"+layout]
        create(path,scope)
        meter = Meter(layout,path,scope)
        dispatch = Dispatch(str(path),scope)
        try:
            nonce = uuid4().hex
            key = "other_free",nonce,now()
            if phase=="claim":
                self.assertEqual(dispatch.ask(key,"reserve")["outcome"],"reserved")
            meter.overlap(nonce,model_sample(),model_sample())
            if phase=="reserve":
                key = "other_free",nonce,now()
            started = now()
            outcome = dispatch.ask(key,phase)
            if layout=="shared":
                self.assertEqual(outcome["outcome"],"expired")
                self.assertGreaterEqual(outcome["at"]-key[2],250_000_000)
                self.assertNotEqual(dispatch.ask(key,"claim")["outcome"],"claimed")
                self.assertFalse(any(e["receipt"] for e in read(path)["events"]))
            else:
                self.assertEqual(outcome["outcome"],"claimed" if phase=="claim" else "reserved")
                if phase=="reserve":
                    self.assertEqual(dispatch.ask(key,"claim")["outcome"],"claimed")
                result = dispatch.complete(key,now(),PAIR)
                self.assertEqual(result["ids"],PAIR)
                meter.replied()
                self.assertEqual(len(read(path)["entries"]),1)
            data = meter.collect()
            writer = data["writer"]
            self.assertLess(writer["start"],started)
            self.assertLess(started,writer.get("chunks",[writer])[0]["ending"])
            self.assertEqual(len(data["rows"]),32)
            self.assertEqual(writer["replay"],0)
        finally:
            dispatch.stop()
