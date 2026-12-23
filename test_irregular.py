from unittest import TestCase
from unittest.mock import Mock,patch
from irregular import Admission,ARMS,MS,REVOKE,schedule


class TestIrregular(TestCase):
    def test_matched_schedule(self):
        trials = list(schedule(84531))
        self.assertEqual(len(trials),144)
        self.assertEqual(len({c["stratum"] for c in trials}),24)
        for j in range(0,len(trials),6):
            group = trials[j:j+6]
            self.assertEqual({c["mode"] for c in group},set(ARMS))
            self.assertEqual([c["mode"] for c in group[3:]],[c["mode"] for c in group[2::-1]])
            for c in group:
                self.assertEqual(c["arrivals"],sorted(group[0]["arrivals"]))
                self.assertEqual(c["priority"],group[0]["priority"])
                self.assertEqual(c["train"],group[0]["train"])
                self.assertEqual(len(c["arrivals"]),64)

    def test_expiry_and_burst(self):
        for hint,received,order in ((1,[False],[16,15]),(2,[True,True],[16,17,15]),(0,[True],[15,16])):
            writer = Mock()
            policy = Admission(writer,0,"notice")
            with patch("irregular.clock",return_value=152*MS) as now:
                policy.submit(dict(index=15,limit=REVOKE,due=150*MS,notice=hint,priority=False),(),"flush",73)
                for i,priority in enumerate(received,16):
                    policy.submit(dict(index=i,priority=priority),(),"quiet",0)
                    if hint and (not priority or i==16 and hint==2):
                        self.assertIsNotNone(policy.waiting)
                now.return_value = 170*MS
                policy.drain()
            self.assertEqual([c.args[0]["index"] for c in writer.submit.call_args_list],order)
