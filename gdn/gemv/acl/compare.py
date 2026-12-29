"""Compare with the local unmodified library only after a bitwise match."""
import ctypes as ct
import gc
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter_ns, thread_time_ns
from types import SimpleNamespace

from check import compare, consume, references, wheel_acl
from fixture import MID, digest, down, forward, projections, swiglu
from host import ARCH, FLAGS
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent


def build(tmp, out):
    so = tmp / "paired.so"
    subprocess.run(["g++", "-O3", "-std=c++17", "-fno-fast-math", "-ffp-contract=off", *FLAGS,
                    "-fPIC", "-shared", HERE / "paired.cc", "-lm", "-o", so], check=True)
    asm = subprocess.check_output(["objdump", "-d", "--disassemble=project_acl", so], text=True)
    assert "<project_acl>:" in asm
    (out / "paired.asm").write_text(asm)
    fn = ct.CDLL(str(so)).project_acl
    fn.argtypes = [ct.c_void_p] * 4
    fn.restype = ct.c_int
    return fn


def measure(variants, expected):
    def sample(name):
        fn = variants[name]
        a, b = perf_counter_ns(), thread_time_ns()
        result = fn()
        cpu, wall = thread_time_ns() - b, perf_counter_ns() - a
        assert torch.equal(result.view(torch.int16), expected.view(torch.int16))
        return dict(cpu=cpu, wall=wall)

    pairs = []
    gc.disable()
    try:
        for name in variants:
            sample(name)
        for i in range(21):
            pairs.append({k: sample(k) for k in list(variants)[::1 if i % 2 == 0 else -1]})
    finally:
        gc.enable()
    summary = {}
    for clock in ("cpu", "wall"):
        ref, new = [[p[name][clock] for p in pairs] for name in variants]
        diff = [a - b for a, b in zip(ref, new)]
        summary[clock] = dict(library_ns=median(ref), candidate_ns=median(new), saved_ns=median(diff),
                              faster_pairs=sum(x > 0 for x in diff),
                              saved_pct=median(100 * d / a for a, d in zip(ref, diff)))
    return dict(summary=summary, pairs=pairs)


def run(tmp, out):
    x, w = projections()
    z = x.unsqueeze(0)
    upstream = forward()
    layer = SimpleNamespace(gate_up_proj=lambda t: (F.linear(t, w), None),
                            act_fn=lambda t: swiglu(t, "rne"),
                            down_proj=lambda t: (down(t), None), expert_gate=None)

    def library():
        return upstream(layer, z)

    direct = consume(F.linear(z, w)[0])
    expected = library()
    assert torch.equal(direct["down"].view(torch.int16), expected[0].view(torch.int16))
    blocked, once = references(x, w)
    reference = consume(blocked)
    fn = build(tmp, out)

    def paired():
        y = torch.empty((1, MID), dtype=torch.bfloat16)
        status = fn(z.data_ptr(), w.data_ptr(), None, y.data_ptr())
        if status:
            raise RuntimeError(status)
        return down(y)

    scratch = torch.full((2 * MID + 2,), -99., dtype=torch.bfloat16)
    activation = torch.full((MID + 2,), -98., dtype=torch.bfloat16)
    packed, y = scratch[1:-1], activation[1:-1]
    assert fn(z.data_ptr(), w.data_ptr(), packed.data_ptr(), y.data_ptr()) == 0
    assert scratch[0] == scratch[-1] == -99 and activation[0] == activation[-1] == -98
    plain = torch.empty_like(y)
    assert fn(z.data_ptr(), w.data_ptr(), None, plain.data_ptr()) == 0
    assert torch.equal(y.view(torch.int16), plain.view(torch.int16))
    result = dict(projection=packed, activation=plain, down=paired()[0])
    checks = {name: {k: compare(t, ref[k]) for k, t in result.items()}
              for name, ref in (("blocked", reference), ("direct", direct))}
    assert all(v["bitwise_different"] == 0 for v in checks["blocked"].values()), checks
    same = all(v["bitwise_different"] == 0 for v in checks["direct"].values())
    acl = wheel_acl() if ARCH == "aarch64" else None
    log = (out / "dispatch.txt").read_text()
    traced = any("primitive,exec,cpu,matmul,gemm:acl," in line and "1x2560:2560x18432" in line
                 for line in log.splitlines())
    allow = bool(acl and acl["commit_matches"] and acl["version_matches"] and traced and same)
    timing = measure(dict(library=library, paired=paired), expected) if allow else None
    return dict(arch=ARCH, flags=FLAGS, torch=torch.__version__, acl=acl, acl_primitive=traced,
                weight_sha256=digest(w), output_sha256=digest(result["down"]),
                direct_vs_last_rounding=compare(direct["projection"], once),
                comparisons=checks, bitwise_match=same, timing=timing)


if __name__ == "__main__":
    assert __debug__
    torch.set_num_threads(1)
    if sys.argv[1] == "trace":
        x, w = projections()
        F.linear(x[None, :], w)
    else:
        assert not os.environ.get("ONEDNN_VERBOSE")
        results = Path(sys.argv[1])
        with tempfile.TemporaryDirectory() as temp:
            report = run(Path(temp), results)
        print(report["comparisons"], report["timing"] and report["timing"]["summary"], flush=True)
        (results / "paired.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
