"""The Ray actor launches this single-threaded child under the order's CPU profile."""
from contextlib import closing
from io import BytesIO
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import torch
from assistant_drill import Desk
from checkpoint_start import empty_policy
from lease_ledger import Ledger
from lease_worker import initial,restore,train,validate_loaded
from migration_lab import identity,snapshot
from recovery_profile import calibrate,observation
from relay_contract import stamp


def machine():
    return dict(baseline=calibrate(),emulator=os.environ["EMULATOR"],**identity())


def run(action,context):
    actor = context["owner"]
    token = context["token"]
    with closing(Desk("/work")) as desk:
        journal = Ledger(desk)
        receipts = []
        states = []
        if action=="source":
            host = machine()
            policy = initial()
            for step in (1,2,3):
                train(policy)
                states.append(observation(policy))
                if step==3:
                    Path("/work/uncommitted").write_bytes(snapshot(policy))
                    break
                receipts.append(journal.commit(token,actor,step,snapshot(policy)))
            return dict(machine=host,receipts=receipts,prepared=states)
        step,blob = journal.read(token,actor)
        if step!=2:
            raise ValueError("invalid restore boundary")
        def decode():
            return torch.load(BytesIO(blob),map_location="cpu",weights_only=True)
        policy = empty_policy()
        restore(policy,decode(),step)
        validate_loaded(policy,decode())
        host = dict(emulator=os.environ["EMULATOR"],**identity())
        expected = context["machine"].copy()
        rows = expected.pop("baseline")
        if host!=expected:
            raise RuntimeError("host changed")
        states.append(observation(policy))
        if states[0]!=rows[1]:
            raise ValueError("unexpected checkpoint state")
        clocks = dict(loaded=stamp())
        verified = []
        for n in (3,4):
            train(policy)
            states.append(observation(policy))
            if states[-1]!=rows[n-1]:
                raise ValueError("continuation diverged")
            payload = snapshot(policy)
            receipts.append(journal.commit(token,actor,n,payload))
            clocks["step"+str(n)] = stamp()
            receipts.append(journal.commit(token,actor,n,payload))
            # Re-open the committed bytes. Step four must use this reconstruction.
            stored,blob = journal.read(token,actor)
            if stored!=n or payload!=blob:
                raise ValueError("bad post-commit read")
            policy = empty_policy()
            restore(policy,decode(),n)
            validate_loaded(policy,decode())
            checked = observation(policy)
            if checked!=rows[n-1]:
                raise ValueError("readback mismatch")
            verified.append(dict(step=n,digest=sha256(blob).hexdigest(),state=checked,at=stamp()))
        return dict(receipts=receipts,states=states,clocks=clocks,readback=verified,
                    child=os.getpid())


if __name__=="__main__":
    if sys.argv[1]=="standby":
        print(json.dumps(dict(child=os.getpid(),machine=machine())),flush=True)
        print(json.dumps(run("target",json.loads(sys.stdin.readline()))))
    else:
        print(json.dumps(machine() if sys.argv[1]=="screen" else run(sys.argv[1],json.load(sys.stdin))))
