"""Shadow dispatch on two observations per location. No authority to change reservations."""
from alarm_review import require
from rollback_cross import ARMS
from topology_review import LABELS,LAYOUTS,POOLS

CALIBRATION = 504074783593905
METHODS = ("latest","confirm","reserve")
BLOCKS = tuple(g+str(i) for g in LABELS for i in (1,2))


def layout(block):
    require(block in BLOCKS,"unknown block")
    return LAYOUTS[int((block[0] in "CD") != (block[1]=="2"))]


def sequence(block,future):
    first = POOLS if block[0] in "AC" else POOLS[::-1]
    # Reverse location order for the repeat. Follow-up reverses the latest pass.
    return ("solo",)+first+(() if future else first[::-1])+("solo",)


def propose(rows):
    choices = {}
    for arm in ARMS:
        row = rows[arm]
        plans = choices[arm] = dict.fromkeys(METHODS)
        lo,hi = sorted(row["solo"])
        if lo*10<hi*9:
            continue
        latest,confirmed = [],[]
        for pool in POOLS:
            x,y = row[pool]
            def meets(r):
                return r["viable"] and r["resident"]>=60 and 10*r["resident"]>=9*hi
            if meets(y):
                latest.append(pool)
                if meets(x):
                    confirmed.append(pool)
        # Separate the admission condition from the ranking change.
        for method,allowed in (("latest",latest),("confirm",confirmed),("reserve",confirmed)):
            if allowed:
                def priority(p):
                    seen = row[p] if method=="reserve" else row[p][-1:]
                    return min(r["burst_ns"] for r in seen),p=="apart"
                plans[method] = max(allowed,key=priority)
    return choices
