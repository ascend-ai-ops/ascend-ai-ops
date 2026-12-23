"""Keep the arithmetic path fixed for the isolated reproducibility experiment."""
import json
import os
from pathlib import Path


def configure(torch):
    if os.environ.get("OPS_REPLAY_PROFILE")!="portable-v1":
        raise ValueError("unknown replay profile")
    torch.set_num_threads(1)
    torch.backends.mkldnn.enabled = False
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)


def calibrate():
    # Only the public synthetic task and fixed seeds are needed on a candidate site.
    from lease_worker import initial, train
    from hashlib import sha256
    policy = initial()
    rows = []
    for _ in range(4):
        train(policy)
        optimizer = policy.optimizer.state_dict()["state"]
        digest = sha256()
        for idx in sorted(optimizer):
            for key in sorted(optimizer[idx]):
                var = optimizer[idx][key]
                digest.update(str((idx,key,str(var.dtype),list(var.shape))).encode())
                digest.update(var.contiguous().numpy().tobytes())
        import torch
        rng = sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
        rows.append(dict(reference=policy.evaluate(),adam=digest.hexdigest(),rng=rng))
    return rows


if __name__=="__main__":
    import torch
    configure(torch)
    cpu = next(s.split(":",1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
               if s.startswith("model name"))
    print(json.dumps(dict(cpu=cpu,calibration=calibrate(),torch=torch.__version__,dispatch=torch.backends.cpu.get_cpu_capability(),
                          mkl=os.environ["MKL_CBWR"],threads=torch.get_num_threads(),
                          mkldnn=torch.backends.mkldnn.enabled,fastpath=torch.backends.mha.get_fastpath_enabled(),
                          flash=torch.backends.cuda.flash_sdp_enabled(),math=torch.backends.cuda.math_sdp_enabled())))
