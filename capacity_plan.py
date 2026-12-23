"""Fixed-window CPU trial. The controller never receives future requests."""
from random import Random
from slot_protocol import MS,sha

ARMS = ("demand","screen","reserve")
LOADS = ("quiet","peak","surge","manual")
LOOK = 200*MS
SPAN = 1650*MS
BATCH = 25*MS
PRIORITY = 100*MS
RECOVERY = 150*MS


def design(seed,site,arms=ARMS,rotate=False):
    rng = Random(seed)
    for repeat in range(6 if rotate else 2):
        sequence = LOADS
        if rotate:
            if len(arms)!=2:
                raise ValueError("rotation requires exactly two arms")
            shift = repeat%3
            active = LOADS[:3]
            sequence = active[shift:]+active[:shift]+LOADS[3:]
        for j,load in enumerate(sequence):
            arrivals = []
            t = 0
            while t<SPAN:
                arrivals.append(t)
                busy = load=="peak" or load in ("surge","manual") and 530*MS<=t<1350*MS
                t += (rng.randint(1250,1850) if busy else rng.randint(7500,11000))*1000
            offset = (j+repeat+int(site=="b"))%len(arms)
            order = arms[offset:]+arms[:offset]
            # Pair each placement with its exact reverse in the second block.
            if rotate:
                order = arms[::-1] if (j+repeat//3+int(site=="b"))%2 else arms
            elif (site=="b")!=bool(repeat):
                order = order[::-1]
            yield dict(load=load,repeat=repeat,due=arrivals,cut=rng.randint(950,1070)*MS,
                       manual=load=="manual",order=order)


def policy(arm,arrivals):
    if arm not in ARMS or any(t>=LOOK for t in arrivals):
        raise ValueError("unavailable information")
    return arm


def acquire(ledger,owner):
    """Adjacent epochs share one order DB. Only a pending automatic transfer may proceed."""
    with ledger.db as db:
        db.execute("BEGIN IMMEDIATE")
        from lease_ledger import SCOPE
        if ledger.desk.snapshot(SCOPE)!=("v1",1,"awaiting_transfer",2,0):
            raise PermissionError("project changed")
        db.execute("UPDATE projects SET mode='auto',epoch=3 WHERE tenant=? AND project=?",SCOPE)
        return ledger.issue_locked(owner,30_000*MS)


def boundary(arm,rules):
    return LOOK if arm in ARMS or arm=='cached' else rules[arm]["boundary"]


def resolve(arm,rules,arrivals):
    if arm=="cached":
        return arm
    if arm in ARMS:
        return policy(arm,arrivals)
    from capacity_search import classify
    when = boundary(arm,rules)
    if any(t>=when for t in arrivals):
        raise ValueError("future observation")
    return rules[arm]["selected"]["plan"][classify(arrivals,when)]
