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
    torch.set_num_threads(1)
    policy = SequencePolicy()
    policy.supervised()
    return policy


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
        policy = initial()
        if payload is not None:
            state = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
            if state["version"] != step + 1:
                raise ValueError("checkpoint version mismatch")
            policy.model.load_state_dict(state["model"])
            policy.optimizer.load_state_dict(state["adam"])
            policy.version = state["version"]
            torch.set_rng_state(state["rng"])
        train(policy)
        buf = BytesIO()
        torch.save(dict(version=policy.version, model=policy.model.state_dict(),
                        adam=policy.optimizer.state_dict(), rng=torch.get_rng_state()), buf)
        self.pending = token, step+1, buf.getvalue()
        return step+1

    def publish(self):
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
