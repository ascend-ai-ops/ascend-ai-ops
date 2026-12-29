"""Ray worker methods also exercised directly in the local CPU smoke test."""
from contextlib import closing, nullcontext
from hashlib import sha256
from io import BytesIO
import os
from time import monotonic_ns, process_time_ns

import torch
from assistant_drill import Desk
from cpu_harness import execute
from cpu_sequence import SequencePolicy
from lease_ledger import Ledger, SCOPE


def train(policy, *, feedback=None, trajectory=None):
    if feedback is not None:
        begin, cpu = monotonic_ns(), process_time_ns()
    with trajectory.capture(policy) if trajectory is not None else nullcontext():
        batch, behavior = policy.sample()
    trace = execute(batch)
    if trajectory is not None:
        batch, trace, behavior = trajectory.consume(batch, trace, behavior)
        feedback["trajectory"] = trajectory.receipt
    result = policy.update(batch, trace, behavior)
    if result[0] != "updated":
        raise RuntimeError("invalid on-policy update")
    if feedback is not None:
        used, end = process_time_ns()-cpu, monotonic_ns()
        from cpu_sequence import fingerprint
        feedback.update(begin_ns=begin, end_ns=end, cpu_ns=used, batch=batch, trace=trace,
                        update=result, output_version=policy.version, output_model=fingerprint(policy.model))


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
    def __init__(self, directory, feedback_run=None):
        self.directory = directory
        self.owner = str(os.getpid())
        self.pending = None
        self.feedback_run = feedback_run
        self.pending_feedback = None
        self.trajectory_used = False

    def identity(self):
        return self.owner

    def prepare(self, token):
        feedback = None
        with closing(Desk(self.directory)) as desk:
            try:
                step, payload = Ledger(desk).read(token, self.owner)
            except PermissionError:
                return "denied"
            if self.feedback_run is not None:
                epoch, = desk.control.execute("SELECT epoch FROM leases WHERE token=? AND owner=?",
                                              (token, self.owner)).fetchone()
                binding = dict(scope=[*SCOPE, self.feedback_run], revision=os.environ["GITHUB_SHA"],
                               owner=self.owner, epoch=epoch, step=step+1,
                               source_sha256=sha256(payload).hexdigest() if payload is not None else None)
                feedback = dict(binding=binding, method="full")
        self.pending=None
        self.pending_feedback = None
        policy = initial()
        if payload is not None:
            state = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
            restore(policy,state,step)
            # Optimizer tensors may alias the input state after loading.
            reference=torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
            validate_loaded(policy,reference)
        trajectory = None
        if feedback is not None and step == 3:
            # Only the actor that committed the replacement may spend this lease on step four.
            from order_trajectory import Trajectory
            if self.trajectory_used:
                raise PermissionError("trajectory grant already consumed")
            self.trajectory_used = True

            def current():
                with closing(Desk(self.directory)) as desk:
                    if Ledger(desk).read(token, self.owner) != (step, payload):
                        raise PermissionError("trajectory source changed")
                    row = desk.control.execute("""SELECT until_ns FROM leases JOIN progress USING(token)
                        WHERE step=3 AND token=? AND owner=? AND epoch=? AND closed IS NULL""",
                        (token, self.owner, epoch)).fetchone()
                    if not row:
                        raise PermissionError("not the replacement lease")
                    return row[0]

            trajectory = Trajectory(binding, current)
        train(policy, feedback=feedback, trajectory=trajectory)
        buf = BytesIO()
        torch.save(dict(version=policy.version, model=policy.model.state_dict(),
                        adam=policy.optimizer.state_dict(), rng=torch.get_rng_state()), buf)
        self.pending = token, step+1, buf.getvalue()
        if feedback is not None:
            feedback["checkpoint_sha256"] = sha256(self.pending[2]).hexdigest()
            self.pending_feedback = feedback
        return step+1

    def publish(self):
        if self.pending is None:
            return "denied"
        token, step, payload = self.pending
        with closing(Desk(self.directory)) as desk:
            try:
                return Ledger(desk).commit(token, self.owner, step, payload, feedback=self.pending_feedback)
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
