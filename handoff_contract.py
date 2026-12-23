"""A closed source ledger may transfer unserved inference only, with a new deployment grant."""
from itertools import product
import json
from pathlib import Path
from random import Random
import sys

from engine_path import expected
from slot_protocol import MS,SLO,sha

ASK = 140*MS
EXPIRES = ASK+100*MS
REVOKE = 195*MS
ROLLBACK = 410*MS
ARRIVALS = [i*10*MS for i in range(64)]
DELAYS = {"prompt":(8,0),"issue_late":(125,0),"deliver_late":(8,125)}
HOSTS = ("source","successor")


def cases(seed,rounds=3):
    rng = Random(seed)
    for number in range(rounds):
        group = list(product(DELAYS,("retain","revoke")))
        rng.shuffle(group)
        for approval,old in group:
            yield dict(approval=approval,old=old,rep=number,train=rng.randint(80,130)*MS)


def contract(commit,run):
    return dict(run=run,commit=commit,ask=ASK,expires=EXPIRES,revoke=REVOKE,rollback=ROLLBACK,
                arrivals=ARRIVALS,approval_ms=DELAYS,service=SLO,holds={"18":225*MS,"39":445*MS},
                initial="decoder-torch",candidate="joint-ort",recovery="joint-torch",
                authority="synthetic-order",units="one accepted batch",copies=3,release=False)


def authorize(bound,reply,at,begin):
    if reply["scope"]!=bound or reply["probe"]!=expected(0):
        raise ValueError("different order or probe")
    if not begin+ASK<=reply["asked"]<=reply["issued"]<=reply["sent"]<=at:
        raise ValueError("approval clock")
    limit = begin+EXPIRES
    if reply["issued"]>=limit:
        return "expired_at_issue"
    if at>=limit:
        return "expired_at_use"
    return "active"


def route(case,begin,now,enabled):
    if enabled and now<begin+ROLLBACK:
        return 1,begin+ROLLBACK
    if case["old"]=="revoke" and now>=begin+REVOKE:
        return None,None
    return (2 if enabled else 0), (begin+REVOKE if case["old"]=="revoke" else None)


if __name__=="__main__":
    fixed = contract(*sys.argv[1:])
    Path("slot-seal.json").write_text(json.dumps(fixed,sort_keys=True)+"\n")
    print(sha(fixed))
