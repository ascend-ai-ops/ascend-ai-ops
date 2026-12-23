"""Isolated replay of immutable lease checkpoints. The probe never writes the ledger."""
from contextlib import closing
from hashlib import sha256
from io import BytesIO
import os
import torch
from assistant_drill import Desk
from checkpoint_lab import investigate
from cpu_sequence import fingerprint
from lease_worker import initial,loaded_fields,restore,train,validate_loaded

DEV=("clean","reset","previous")
HELD=("clean","reset","previous","moment","rate","rng")
BASE=["version","model"]


def decode(blob):
    return torch.load(BytesIO(blob),map_location="cpu",weights_only=True)


def replay(step,mode,blobs):
    source=decode(blobs[step])
    candidate=decode(blobs[step])
    policy=initial()
    restore(policy,candidate,step)
    if mode=="reset":
        policy.optimizer.state.clear()
    elif mode=="previous":
        policy.optimizer.load_state_dict(decode(blobs[step-1])["adam"])
    elif mode=="moment":
        for values in policy.optimizer.state.values():
            values["exp_avg"].zero_()
    elif mode=="rate":
        policy.optimizer.param_groups[0]["lr"]*=0.5
    elif mode=="rng":
        torch.manual_seed(2026)
    checks=loaded_fields(policy,source)
    try:
        validate_loaded(policy,source)
        allowed=True
    except ValueError:
        allowed=False
    # Even a denied variant is scored on a disposable copy. No prepare/publish calls.
    train(policy)
    return dict(step=step,mode=mode,observations=checks,allowed=allowed,
                expected=fingerprint_from_blob(blobs[step+1]),resumed=fingerprint(policy.model))


def fingerprint_from_blob(blob):
    p=initial()
    p.model.load_state_dict(decode(blob)["model"])
    return fingerprint(p.model)


def study(directory,lease):
    with closing(Desk(directory)) as desk:
        desk.control.execute("PRAGMA query_only=ON")
        rows=desk.control.execute("SELECT step,payload FROM progress ORDER BY step").fetchall()
        blobs=dict(rows)
        signatures=[sha256(payload).hexdigest() for step,payload in rows]
        if signatures!=[r[3] for r in lease["steps"]]:
            raise ValueError("wrong source")
        development=[replay(2,mode,blobs) for mode in DEV]
        decision=investigate(development,BASE,list(development[0]["observations"]))
        held=[replay(n,mode,blobs) for n in (3,4,5) for mode in HELD]
        if rows!=desk.control.execute("SELECT step,payload FROM progress ORDER BY step").fetchall():
            raise ValueError("ledger changed")
    return dict(commit=lease["commit"],release=False,producer=os.getpid(),
                inputs=signatures,models=[fingerprint_from_blob(b) for b in blobs.values()],
                development=development,decision=decision,held=held)
