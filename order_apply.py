"""One-step isolated canary. Always compare the actual serialized state before publishing."""
from contextlib import closing
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import monotonic_ns,process_time_ns

import torch
from assistant_drill import Desk
from checkpoint_start import empty_policy
from lease_ledger import Ledger
from lease_worker import restore,validate_loaded,train


def direct(blob, *, feedback=None):
    def read():
        return torch.load(BytesIO(blob),map_location="cpu",weights_only=True)
    policy = empty_policy()
    restore(policy,read(),2)
    validate_loaded(policy,read())
    train(policy, feedback=feedback)
    stream = BytesIO()
    torch.save(dict(version=policy.version,model=policy.model.state_dict(),
                    adam=policy.optimizer.state_dict(),rng=torch.get_rng_state()),stream)
    return stream.getvalue()


def prepare(worker,token,step,*,candidate=direct):
    # This wrapper is only used on the replacement actor in the synthetic outage drill.
    worker.pending = None
    if type(step) is not int or step not in (3,4):
        raise ValueError("unapproved step")
    begin = monotonic_ns()
    with closing(Desk(worker.directory)) as desk:
        prior,blob = Ledger(desk).read(token,worker.owner)
    if prior!=step-1:
        raise ValueError("wrong source step")
    if worker.prepare(token)!=step:
        worker.pending = None
        raise PermissionError("baseline unavailable")
    # An exception during verification must not leave a publishable proposal behind.
    _,_,baseline = worker.pending
    selected = worker.pending_feedback
    worker.pending = None
    worker.pending_feedback = None
    at = monotonic_ns()
    chosen = baseline
    proposal = None
    cpu = 0
    method = "full"
    comparison = None
    if step==3:
        trial = dict(binding=selected["binding"], method="direct") if selected is not None else None
        start = process_time_ns()
        proposed = candidate(blob) if trial is None else candidate(blob, feedback=trial)
        cpu = process_time_ns()-start
        proposal = sha256(proposed).hexdigest()
        if trial is not None:
            trial["checkpoint_sha256"] = proposal
        if proposed==baseline:
            chosen,method = proposed,"direct"
            selected,comparison = trial,selected
        else:
            method = "fallback"
            comparison = trial
    with closing(Desk(worker.directory)) as desk:
        if Ledger(desk).read(token,worker.owner)!=(prior,blob):
            raise ValueError("source changed during comparison")
    worker.pending = token,step,chosen
    worker.pending_feedback = selected
    result = dict(owner=worker.owner,step=step,method=method,source=sha256(blob).hexdigest(),
                  baseline=sha256(baseline).hexdigest(),candidate=proposal,chosen=sha256(chosen).hexdigest(),
                  begin=begin,compared_at=at,ready=monotonic_ns(),candidate_cpu_ns=cpu,
                  program=sha256(Path(__file__).with_name("checkpoint_start.py").read_bytes()).hexdigest())
    if comparison is not None:
        result["comparison_feedback"] = comparison
    return result


def negative_cases():
    from tempfile import TemporaryDirectory
    from lease_ledger import SCOPE
    from lease_worker import Worker
    with TemporaryDirectory() as directory,closing(Desk(directory)) as desk:
        desk.configure(SCOPE,"v1")
        worker = Worker(directory)
        ledger = Ledger(desk)
        token = ledger.issue(worker.identity(),60_000_000_000)
        for step in (1,2):
            if worker.prepare(token)!=step or worker.publish()!="committed":
                raise RuntimeError("baseline missing")
        row = prepare(worker,token,3,candidate=lambda blob:blob)
        if row["method"]!="fallback" or row["baseline"]!=row["chosen"] or row["candidate"]==row["chosen"]:
            raise RuntimeError("accepted previous step")
        def broken(blob):
            raise InterruptedError("cancel evaluation")
        try:
            prepare(worker,token,3,candidate=broken)
        except InterruptedError:
            pass
        else:
            raise RuntimeError("missed cancellation")
        if worker.publish()!="denied":
            raise RuntimeError("stranded candidate published")
        def cancel(blob):
            ledger.close(token,worker.owner)
            return direct(blob)
        try:
            prepare(worker,token,3,candidate=cancel)
        except PermissionError:
            pass
        else:
            raise RuntimeError("revocation lost")
        if worker.publish()!="denied" or len(ledger.receipts())!=2:
            raise RuntimeError("revoked work leaked")
        print("Previous-step substitution, cancelled evaluation and revoked lease held")


if __name__=="__main__":
    negative_cases()
