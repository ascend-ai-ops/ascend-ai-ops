"""Exact per-update state observations for the isolated CPU placement experiment."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import monotonic_ns, process_time_ns


def configure(torch):
    if os.environ.get("OPS_REPLAY_PROFILE")!="portable-v1":
        raise ValueError("unknown replay profile")
    torch.set_num_threads(1)
    torch.backends.mkldnn.enabled = False
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)


def observation(policy):
    import torch
    optimizer = policy.optimizer.state_dict()["state"]
    digest = sha256()
    for idx in sorted(optimizer):
        for key in sorted(optimizer[idx]):
            var = optimizer[idx][key]
            digest.update(str((idx,key,str(var.dtype),list(var.shape))).encode())
            digest.update(var.contiguous().numpy().tobytes())
    rng = sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
    return dict(reference=policy.evaluate(),adam=digest.hexdigest(),rng=rng)


def equal(a,b):
    return json.dumps(a,sort_keys=True,allow_nan=False)==json.dumps(b,sort_keys=True,allow_nan=False)


def measure(expected=None,perturb=None):
    """Stop only on an observed contradiction. A matching prefix never grants admission."""
    from lease_worker import initial, train
    if expected is not None and len(expected)!=4:
        raise ValueError("four observations required")
    begin = monotonic_ns()
    start = process_time_ns()
    policy = initial()
    rows = []
    stamps = []
    def mark():
        stamps.append([monotonic_ns()-begin,process_time_ns()-start])
    mark()
    for index in range(4):
        train(policy)
        if perturb:
            perturb(index+1,policy)
        rows.append(observation(policy))
        mismatch = expected is not None and not equal(rows[-1],expected[index])
        mark()
        if mismatch:
            break
    return dict(rows=rows,elapsed=stamps)


def calibrate():
    return measure()["rows"]


def hardware(torch):
    cpu = next(s.split(":",1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
               if s.startswith("model name"))
    return dict(cpu=cpu,torch=torch.__version__,dispatch=torch.backends.cpu.get_cpu_capability(),
                mkl=os.environ["MKL_CBWR"],threads=torch.get_num_threads(),
                mkldnn=torch.backends.mkldnn.enabled,fastpath=torch.backends.mha.get_fastpath_enabled(),
                flash=torch.backends.cuda.flash_sdp_enabled(),math=torch.backends.cuda.math_sdp_enabled())


def screen(target,identity,perturb=None):
    observed = measure(target["calibration"],perturb)
    actual = dict(identity,calibration=observed["rows"])
    return dict(cpu=actual,elapsed=observed["elapsed"],
                eligible=equal(dict(actual,cpu=""),dict(target,cpu="")))


if __name__=="__main__":
    import torch
    configure(torch)
    identity = hardware(torch)
    if sys.argv[1:2]==["drill"]:
        from screening_trial import intervene
        step = int(sys.argv[2])
        if step not in (1,2,4):
            raise ValueError("unrecognized intervention")
        print(json.dumps(screen(json.load(sys.stdin),identity,intervene("rng",step))))
    elif sys.argv[1:]==["screen"]:
        print(json.dumps(screen(json.load(sys.stdin),identity)))
    else:
        print(json.dumps(dict(identity,calibration=calibrate())))
