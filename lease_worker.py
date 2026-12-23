"""Ray worker methods also exercised directly in the local CPU smoke test."""
from contextlib import closing
from io import BytesIO
import os

import torch
from assistant_drill import Desk
from cpu_harness import execute
from cpu_sequence import SequencePolicy
from lease_ledger import Ledger


def train(policy):
    batch, behavior = policy.sample()
    result = policy.update(batch, execute(batch), behavior)
    if result[0] != "updated":
        raise RuntimeError("invalid on-policy update")


def initial():
    if os.environ.get("OPS_REPLAY_PROFILE"):
        from recovery_profile import configure
        configure(torch)
    torch.set_num_threads(1)
    policy = SequencePolicy()
    policy.supervised()
    return policy


def same_state(a,b):
    if type(a) is not type(b):
        return False
    if isinstance(a,torch.Tensor):
        return a.dtype==b.dtype and a.shape==b.shape and torch.equal(a,b)
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same_state(v,b[k]) for k,v in a.items())
    if isinstance(a,(list,tuple)):
        return len(a)==len(b) and all(same_state(x,y) for x,y in zip(a,b))
    return a==b


def loaded_fields(policy,source):
    loaded=dict(model=policy.model.state_dict(),version=policy.version,
                adam=policy.optimizer.state_dict(),rng=torch.get_rng_state())
    return {key:same_state(value,source[key]) for key,value in loaded.items()}


def validate_loaded(policy,source):
    mismatches=[k for k,ok in loaded_fields(policy,source).items() if not ok]
    if mismatches:
        raise ValueError("restore mismatch: "+",".join(mismatches))


def restore(policy,state,step):
    if type(state["version"]) is not int or state["version"]!=step+1:
        raise ValueError("checkpoint version mismatch")
    policy.model.load_state_dict(state["model"])
    policy.optimizer.load_state_dict(state["adam"])
    policy.version=state["version"]
    torch.set_rng_state(state["rng"])


class Worker:
    def __init__(self, directory):
        self.directory = directory
        self.owner = str(os.getpid())
        self.pending = None

    def identity(self):
        return self.owner

    def prepare(self, token):
        with closing(Desk(self.directory)) as desk:
            try:
                step, payload = Ledger(desk).read(token, self.owner)
            except PermissionError:
                return "denied"
        self.pending=None
        policy = initial()
        if payload is not None:
            state = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
            restore(policy,state,step)
            # Optimizer tensors may alias the input state after loading.
            reference=torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
            validate_loaded(policy,reference)
        train(policy)
        buf = BytesIO()
        torch.save(dict(version=policy.version, model=policy.model.state_dict(),
                        adam=policy.optimizer.state_dict(), rng=torch.get_rng_state()), buf)
        self.pending = token, step+1, buf.getvalue()
        return step+1

    def publish(self):
        if self.pending is None:
            return "denied"
        token, step, payload = self.pending
        with closing(Desk(self.directory)) as desk:
            try:
                return Ledger(desk).commit(token, self.owner, step, payload)
            except PermissionError:
                return "denied"

    def evaluate(self, token):
        with closing(Desk(self.directory)) as desk:
            step, payload = Ledger(desk).read(token, self.owner)
        policy = initial()
        state = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
        policy.model.load_state_dict(state["model"])
        policy.version = state["version"]
        return policy.evaluate()
