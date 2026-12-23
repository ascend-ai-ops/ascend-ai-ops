"""Bounded shadow experiments. Interventions never run on the actual candidate or order."""
import json
import sys
from time import monotonic_ns

from recovery_profile import measure


def intervene(kind,step):
    def change(n,policy):
        if n!=step:
            return
        import torch
        if kind=="rng":
            # Next sample reseeds. Checking only the last state will miss an intermediate shift.
            torch.rand(1)
        elif kind=="adam":
            state = next(iter(policy.optimizer.state.values()))
            with torch.no_grad():
                state["exp_avg"].view(-1)[0].add_(0.125)
        else:
            raise ValueError("unknown perturbation")
    return change


def pairs(reference):
    # Rehearse the unperturbed trajectory once to exclude import and optimizer startup.
    if measure()["rows"]!=reference:
        raise RuntimeError("warmup changed")
    result = []
    cases = [("clean",0)]+[("rng",i) for i in range(1,5)]+[("adam",4)]
    for batch in (0,1):
        for pos,(kind,step) in enumerate(cases if batch==0 else cases[::-1]):
            order = ["full","prefix"] if (cases.index((kind,step))+batch)%2==0 else ["prefix","full"]
            runs = {}
            for mode in order:
                t0 = monotonic_ns()
                sample = measure(reference if mode=="prefix" else None,intervene(kind,step))
                runs[mode] = dict(sample,start=t0,end=monotonic_ns())
            result.append(dict(batch=batch,position=pos,kind=kind,step=step,order=order,runs=runs))
    return dict(protocol="one-change-v1",cap=4,pairs=result,release=False)


if __name__=="__main__":
    print(json.dumps(pairs(json.load(sys.stdin))))
