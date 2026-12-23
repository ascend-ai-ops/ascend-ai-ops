"""Only already arrived, dependency-ready batches participate in a scheduling choice."""
from random import Random

POLICIES = ("retry","protected","deadline")
SCENARIOS = ("burst","retry","quota")


def stream(seed,case):
    if case not in SCENARIOS:
        raise ValueError("unknown arrival class")
    rng = Random(str(seed)+"/dispatch/"+case)
    group = rng.randrange(38,91)
    width = rng.randrange(80_000,240_001)
    arrivals = []
    first = {}
    for i in range(180):
        chunk = rng.randrange(2)
        at = i*10_000_000+rng.randrange(40_000)
        if group<=i<group+60:
            at = group*10_000_000+(i-group)*width+rng.randrange(40_000)
        first[i] = at,chunk
        arrivals.append([at,i,chunk,False])
    for i in range(group,group+60):
        at,chunk = first[i]
        if case=="burst":
            arrivals.append([at+rng.randrange(150_000,5_000_000),180+i-group,rng.randrange(2),False])
        else:
            arrivals.append([at+rng.randrange(1_000_000,14_000_000),i,chunk,True])
    return sorted(arrivals)


class Ready:
    def __init__(self,items,policy):
        if policy not in ("fifo",*POLICIES):
            raise ValueError("unknown policy")
        self.items,self.policy = items,policy
        self.cursor = 0
        self.pending = []
        self.first = {}
        self.sent = set()
        self.trace = []

    def next_due(self):
        return 0 if self.pending else self.items[self.cursor][0]

    def peek(self,tick):
        while self.cursor<len(self.items) and self.items[self.cursor][0]<=tick:
            at,rid,_,retry = self.items[self.cursor]
            if not retry:
                self.first[rid] = at
            self.pending.append(self.cursor)
            self.cursor += 1

        def priority(i):
            _,rid,_,retry = self.items[i]
            if self.policy=="protected":
                return (rid%5!=0,self.first[rid],i)
            if self.policy=="retry":
                return (not retry,i)
            if self.policy=="deadline":
                return (self.first[rid],i)
            return (i,)

        selected = min((i for i in self.pending if not self.items[i][3]
                        or self.items[i][1] in self.sent),key=priority)
        return selected

    def choose(self,tick):
        selected = self.peek(tick)
        self.pending.remove(selected)
        self.sent.add(self.items[selected][1])
        self.trace.append([tick,selected])
        return selected
