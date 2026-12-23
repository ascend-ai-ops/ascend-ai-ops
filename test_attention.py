from unittest import TestCase
from itertools import product

from attention_plan import propose,sequence,reasons
from attention_review import independent,judge
from query_pair import validate_commands


def sample(**changes):
    baseline = dict(timely=180,p95_ns=14_000_000,steps=120,duration_ns=14_000_000,
                    cpu_ns=8_000_000,infer=dict(wait_ns=5_000_000),peak=100,elapsed=100,
                    protected=list(range(0,180,5)),tenants=[90,90])
    return dict(baseline,**changes)


class Attention(TestCase):
    def test_limits_and_independent_replay(self):
        a = sample()
        b = sample(cpu_ns=6_000_000,duration_ns=11_000_000)
        self.assertEqual(propose(a,b),dict(plain="table",reserve="table"))
        for steps,timely,cpu,elapsed,peak,wait in product((99,100,108),(179,180),(7200000,7200001),
                                                          (110,111),(110,111),(1,15_000_000)):
            c = dict(b,steps=steps,timely=timely,cpu_ns=cpu,elapsed=elapsed,peak=peak,infer=dict(wait_ns=wait))
            self.assertEqual(propose(a,c),independent(a,c))
        self.assertEqual(reasons(a,dict(b,steps=99)),["learning","floor"])
        self.assertEqual(reasons(a,dict(b,protected=[])),["service"])
        self.assertEqual(propose(a,dict(b,peak=111)),dict(plain="last",reserve="last"))
        self.assertEqual(propose(dict(a,timely=178),dict(b,steps=92)),dict(plain=None,reserve=None))

    def test_order_and_full_command_check(self):
        for g in "ABCD":
            self.assertEqual(sequence(g,True),sequence(g,False)[::-1])
        expected = [[a,b] for held in (False,True) for a,b,c in product(range(4),range(4),range(8))
                    if ((a+b+c)%4==0)==held]
        commands = {m+"/"+e:list(expected) for m in ("decoder","table") for e in ("torch","ort")}
        validate_commands(commands,"table")
        self.assertRaises(ValueError,validate_commands,commands)
        commands["table/ort"][-1] = [100,100]
        self.assertRaises(ValueError,validate_commands,commands,"table")

    def test_engine_and_method_are_separate(self):
        item = dict(choice=dict(plain="last",reserve="table"),available=dict(last=False,table=True),
                    metrics=dict(last=dict(protected=33),table=dict(protected=36)))
        r = judge(dict(A=[item]))
        self.assertEqual((r["method"],r["engine"],r["release"]),("repeat-reserve","repeat",False))
        rejected = dict(item,choice=dict(plain="last",reserve=None),available=dict(last=True,table=False))
        r = judge(dict(A=[item],B=[rejected]))
        self.assertEqual((r["method"],r["engine"]),("keep-plain","leave-unchanged"))
