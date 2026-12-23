import unittest
from unittest.mock import patch

from delivery_gate import turn_contract
from delivery_turn import Turn,program,verify_turn
from slot_protocol import MS


class Sink:
    def __init__(self):
        self.admitted = []

    def submit(self,event,*args):
        self.admitted.append(event["index"])


class SingleWriter(unittest.TestCase):
    def test_no_extra_allocation(self):
        timeline = list(program(True))
        self.assertEqual(len(turn_contract("c","r")["steering"]),30)
        for scenario in (6,14):
            trials = [settings for n,settings in timeline if n==scenario]
            self.assertEqual(len(trials),8)
            self.assertEqual([(v["ms"],v["turn"]) for v in trials[:4]],
                             [(v["ms"],v["turn"]) for v in reversed(trials[4:])])
        self.assertEqual(len(list(program(False))),16)

    def test_next_priority_before_cutoff(self):
        backend = Sink()
        turn = Turn(backend,0)
        events = [{"index":i,"limit":195*MS} for i in range(64)]
        with patch("delivery_turn.clock",return_value=153*MS):
            turn.submit(events[15],(),"flush",73)
            self.assertFalse(backend.admitted)
        with patch("delivery_turn.clock",return_value=163*MS):
            turn.submit(events[16],(),"quiet",0)
        self.assertEqual(backend.admitted,[16,15])
        events[15].update(returned=152*MS,enqueued=164*MS)
        events[16].update(enqueued=163*MS)
        case,row = {"turn":True,"mode":"shared"},{"events":events,"begin":0}
        self.assertEqual(verify_turn(case,row)["reordered"],1)
        events[15]["enqueued"] = 160*MS
        with self.assertRaisesRegex(ValueError,"premature"):
            verify_turn(case,row)

    def test_release_when_no_priority_has_returned(self):
        backend = Sink()
        turn = Turn(backend,0)
        with patch("delivery_turn.clock",return_value=153*MS):
            turn.submit({"index":15,"limit":195*MS},(),"flush",73)
        with patch("delivery_turn.clock",return_value=168*MS):
            turn.tick()
        self.assertEqual(backend.admitted,[15])
