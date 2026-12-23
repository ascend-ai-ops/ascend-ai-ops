"""Synthetic region and workload sampled after proposal freeze."""
from itertools import permutations
from random import Random

CASES=("burst","retry","quota")
ARMS=("S0","P0","P1")


def schedule(seed,case):
    rng=Random(str(seed)+"/"+case)
    # Original requests have an increasing identity. Retries repeat earlier inputs.
    items=[]
    for i in range(180):
        due=i*10_000_000+rng.randrange(500_000)
        items.append([due,i,rng.randrange(2),False])
    offset=rng.randrange(40,90)
    for j in range(60):
        rid=offset+j
        retry=case=="retry"
        due=(items[rid][0]+rng.randrange(1,5)*1_000_000 if retry else
             offset*10_000_000+j*(1_000_000 if case=="burst" else 5_000_000)+rng.randrange(500_000))
        items.append([due,rid if retry else 180+j,items[rid][2] if retry else rng.randrange(2),retry])
    return sorted(items)


def design(seed):
    rng=Random(seed)
    orders=list(permutations(ARMS))
    start=rng.choice(orders)
    cases=list(CASES)
    rng.shuffle(cases)
    cells=list(range(4))
    rng.shuffle(cells)
    return [dict(case=case,order=list(start[i:]+start[:i]),quota=7500 if case=="quota" else 10000,
                 cells=cells[i:]+cells[:i]) for i,case in enumerate(cases)]
