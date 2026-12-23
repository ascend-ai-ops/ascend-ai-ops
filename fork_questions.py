"""Shadow study of observation timing. No policy selected here can authorize a write."""
from contextlib import closing
from itertools import combinations
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from checkpoint_lab import investigate, evaluate
from fork_journal import create, commit, head, inspect, promote
from meter_volume import Fenced, open_existing

FIELDS = ("reachable","writer","epoch","prefix")
BASE = ("valid_order",)


def case(message,before=(),during=(),lag=0,after=()):
    # A stopped clock between each intervention and observation makes the interleaving explicit.
    with TemporaryDirectory() as parent:
        db = Path(parent)/"book"
        book,a,b = ("a"*32,"b"*32,"c"*32)
        create(db,book,primary=True)
        promote(db,book,a,0,head([]),head([]))
        for i in range(lag+1):
            commit(db,book,a,1,head([]),dict(message,run="history-"+str(i)))
        history = inspect(db,book)
        local = history[:1]
        path,writer,epoch = db,a,1

        def intervene(actions):
            nonlocal path,writer,epoch,local
            for action in actions:
                if action=="disconnect":
                    path = db.with_suffix(".offline")
                elif action=="reconnect":
                    path = db
                elif action=="rotate":
                    promote(db,book,b,1,head(history),head(local))
                elif action=="return":
                    promote(db,book,a,2,head(history),head(local))
                elif action=="wrong_writer":
                    writer = b
                elif action=="wrong_epoch":
                    epoch = 2
                elif action=="diverge":
                    local = [[1,a,dict(local[0][2],compute=99),"inserted"]]
                else:
                    raise ValueError(action)

        def observe():
            if not path.exists():
                return dict.fromkeys(FIELDS,False)
            with closing(open_existing(path)) as con:
                generation,holder = con.execute("SELECT epoch,writer FROM grant_state").fetchone()
            return dict(reachable=True,writer=writer==holder,epoch=epoch==generation,
                        prefix=inspect(path,book)[:len(local)]==local)

        intervene(before)
        first = observe()
        intervene(during)
        last = observe()
        intervene(after)
        try:
            commit(path,book,writer,epoch,head(local),message)
            ok = True
        except Fenced:
            ok = False
        except sqlite3.OperationalError:
            if path.exists():
                raise
            ok = False
        observed = inspect(db,book)
        expected = history+([[1,a,message,"inserted"]] if ok else [])
        if observed!=expected:
            raise ValueError("receipt disagrees with durable record")
        return dict(observations=dict(valid_order=True,**first,
                    **{"late_"+k:v for k,v in last.items()}),expected=True,resumed=ok)


def study(message):
    # First fit a check list, then independently change when the same probes run.
    faults = ("wrong_writer","wrong_epoch","diverge","disconnect")
    train = [case(message)]+[case(message,(f,)) for f in faults]
    early = investigate(train,BASE,BASE+FIELDS)["candidate"]
    if not early:
        raise ValueError("no baseline")
    varied = [case(message,during=(f,)) for f in faults]
    gap = investigate(train+varied,early,BASE+FIELDS)
    if gap["candidate"] is not None:
        raise ValueError("counterexample not reproduced")
    # Keep exactly one measurement per field. Disallow another check and the result itself.
    selected = None
    for size in range(1,len(FIELDS)+1):
        for delayed in combinations(FIELDS,size):
            proposal = [("late_" if key in delayed else "")+key for key in early]
            if not any(evaluate(train+varied,proposal).values()):
                selected = proposal
                break
        if selected:
            break
    if selected is None:
        raise ValueError("no solution within timing budget")
    held = [case(message,during=pair,lag=2) for pair in combinations(faults,2)]
    held += [case(message,during=("rotate",),lag=1),case(message,during=("rotate","return"),lag=3),
             case(message,("disconnect",),("reconnect",),lag=2),case(message,lag=5)]
    # A counterexample even to the selected observer. Never replace the in-transaction guard.
    boundary = [case(message,lag=2),case(message,lag=2,after=("rotate",))]
    limit = investigate(boundary,selected,BASE+FIELDS+tuple("late_"+k for k in FIELDS))
    return dict(boundary=evaluate(boundary,selected),unresolved=limit["candidate"] is None,
                baseline=early,ambiguous=gap["ambiguous_pairs"],candidate=selected,
                held=len(held),accepted=sum(x["resumed"] for x in held),
                before=evaluate(held,early),after=evaluate(held,selected),release=False)


if __name__=="__main__":
    msg = json.loads(Path(__file__).with_name("examples").joinpath(
        "fork-51300143809.json").read_bytes())["receiver"]["events"][0]
    print(json.dumps(study(msg),indent=2))
