"""Fresh paired workload. Its seed is sampled only after sealing all comparisons."""
from random import Random

from delivery_pressure import confirmed_contract
from slot_protocol import MS,SLO

POLICIES = ("shared","adaptive","borrow","guarded")
# No policy can see this script. A case can block both workers before a protected request.
STRESS = (
    ("late_pair","writer","issue_late","revoke",True),
    ("file_pair","flush","prompt","retain",True),
    ("writer_pair","writer","deliver_late","retain",True),
    ("file_single","flush","issue_late","retain",False),
    ("writer_single","writer","prompt","revoke",False),
    ("transport_single","transport","deliver_late","retain",False),
)


def contract(commit,run):
    return dict(confirmed_contract(commit,run),modes=list(POLICIES),overlap=[list(s) for s in STRESS],
                copies=6,repeats=6,first_ms=[61,105],second_ms=[85,135],trigger=[12,14],
                ordinary_in_secondary=1,guard_ms=SLO["priority_ms"],comparison="mirrored")


def blocks(seed):
    rng = Random(seed)
    pairs = []
    for name,site,approval,old,dual in STRESS:
        for rep in range(3):
            order = list(POLICIES)
            rng.shuffle(order)
            at = rng.randint(12,14)
            case = dict(approval=approval,old=old,site=site,stratum=name,train=rng.randint(80,129)*MS,
                        at=at,ms=rng.randint(61,105),second_ms=rng.randint(85,135) if dual else 0,
                        repeat=rep,target=16)
            pairs.extend([(case,False,order),(case,True,order[::-1])])
    rng.shuffle(pairs)
    for block,(case,reverse,order) in enumerate(pairs):
        for mode in order:
            yield dict(case,mode=mode,block=block,reverse=reverse)


if __name__=="__main__":
    import json
    from pathlib import Path
    import sys
    Path("slot-seal.json").write_text(json.dumps(contract(*sys.argv[1:]),sort_keys=True)+"\n")
