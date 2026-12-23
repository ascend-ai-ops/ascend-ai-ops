"""Restore the pinned CPU policy without discarding a freshly supervised model."""
from io import BytesIO
import os
from time import monotonic_ns,process_time_ns

import torch
from cpu_sequence import SequencePolicy
from lease_worker import initial,restore,train,validate_loaded
from recovery_profile import configure,observation


def empty_policy():
    if os.getenv("OPS_REPLAY_PROFILE"):
        configure(torch)
    torch.set_num_threads(1)
    policy = SequencePolicy()
    # load_state_dict replaces all parameters and Adam groups, including lr.
    policy.optimizer = torch.optim.Adam(policy.model.parameters(),lr=0.002)
    return policy


def replay(blob,method,change=None):
    if method not in ("full","direct"):
        raise ValueError(method)
    wall = monotonic_ns()
    cpu = process_time_ns()
    def decode():
        return torch.load(BytesIO(blob),map_location="cpu",weights_only=True)
    policy = initial() if method=="full" else empty_policy()
    restore(policy,decode(),2)
    if change:
        change(policy)
    validate_loaded(policy,decode())
    first = [monotonic_ns()-wall,process_time_ns()-cpu]
    states = [observation(policy)]
    for _ in range(2):
        train(policy)
        states.append(observation(policy))
    return dict(method=method,loaded=first,elapsed=[monotonic_ns()-wall,process_time_ns()-cpu],
                rows=states)


def pairs(blob,reference):
    # Warmed CPU trials. Interleave ABBA and BAAB to reverse the starting arm.
    expected = ["full","direct","direct","full","direct","full","full","direct"]
    checks = []
    for method in expected:
        row = replay(blob,method)
        if row["rows"]!=reference:
            raise ValueError("divergence in "+method)
        checks.append(row)
    def reset(p):
        p.optimizer.state.clear()
    def rate(p):
        p.optimizer.param_groups[0]["lr"]*=.5
    def rng(p):
        torch.rand(1)
    negative = {}
    for change in (reset,rate,rng):
        try:
            replay(blob,"direct",change)
        except ValueError as exc:
            negative[change.__name__] = str(exc)
        else:
            raise ValueError("missed corrupt restore")
    return dict(trials=checks,denied=negative)
