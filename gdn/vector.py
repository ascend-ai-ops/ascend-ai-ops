"""Use the original binder experiment's warm prefix path for all math variants."""
import ctypes
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import re
from statistics import median
import subprocess
import sys
from time import perf_counter_ns, thread_time_ns

# A warm disk entry may have a shared library but no adapter.lib_code.
# Require fresh source and the emitted assembly for the same candidate.
os.environ["TILELANG_DISABLE_CACHE"] = "1"
import tilelang
import tilelang.cpu.language as T
import torch

from ascend_host import bind, load_host, TILES
from build import ARM_FLAGS
from host import gate, model_weights, prepare, validate


SOURCE = Path(__file__).resolve().with_name("gate_math.cc")
DIGEST = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
FLAGS = ["-O3", *ARM_FLAGS, str(SOURCE), "-DGDN_REV_" + DIGEST]


def external_gate():
    @T.prim_func
    def compute(
        G: T.Tensor((64, 32), "float32"),
        Y: T.Tensor((64, 32), "float32"),
        LogW: T.Tensor((32,), "float32"),
        A: T.Tensor((64, 32), "float32"),
        B: T.Tensor((64, 32), "float32"),
        Bias: T.Tensor((32,), "float32"),
    ):
        with T.Kernel(1):
            T.evaluate(T.call_extern("int32", "gdn_gate32",
                                      G.data, Y.data, LogW.data, A.data, B.data, Bias.data))
    return compute


def load_kernels(folder):
    kernels = {"original": gate(64, 32)}
    for name, flags in (("hoisted", []), ("simd", ["-DGDN_VECTOR", "-lmvec"])):
        build = tilelang.jit(target="c", execution_backend="cython", compile_flags=FLAGS + flags)(external_gate)
        kernels[name] = build()
    prefix = "_ZGVnN4v_" if platform.machine() == "aarch64" else "_ZGVbN4v_"
    symbols = {}
    for name, k in kernels.items():
        code = k.adapter.lib_code
        assert "int32_tcall(float*G,float*Y,float*LogW,float*A,float*B,float*Bias)" in re.sub(r"\s+", "", code)
        if name != "original":
            assert "int32_tgdn_gate32(float*,float*,float*,float*,float*,float*)" in re.sub(r"\s+", "", code)
        (folder / (name + ".cpp")).write_text(code)
        disassembly = subprocess.check_output(["objdump", "-d", k.adapter.lib._name], text=True)
        evidence = [l.strip() for l in disassembly.splitlines() if re.search(r"\b(bl|callq?)\s+.*(?:logf|expf)@", l)]
        (folder / (name + ".calls")).write_text("\n".join(evidence) + "\n")
        symbols[name] = sorted(set(re.findall(r"<([^>]*?(?:logf|expf))@", "\n".join(evidence))))
        for fn in ("expf", "logf"):
            assert (prefix + fn in symbols[name]) == (name == "simd"), symbols
    return kernels, symbols


def bench(calls, cases):
    runs = []
    count = 24 * 48
    for order in list(itertools.permutations(calls)) * 2:
        sample = {}
        for label in order:
            call = calls[label]
            start, cpu = perf_counter_ns(), thread_time_ns()
            for j in range(count):
                call(*cases[j % 2], **TILES)
            cpu, wall = thread_time_ns() - cpu, perf_counter_ns() - start
            sample[label] = dict(cpu_ns=cpu / count, wall_ns=wall / count)
        runs.append(sample)
    summary = {}
    for a, b in itertools.combinations(calls, 2):
        for clock in ("cpu_ns", "wall_ns"):
            base, new = ([sample[label][clock] for sample in runs] for label in (a, b))
            gains = [1 - y / x for x, y in zip(base, new)]
            summary[f"{a}_to_{b}_{clock}"] = dict(base=median(base), candidate=median(new),
                                                   fraction=median(gains), wins=sum(x > 0 for x in gains))
    return dict(calls_per_window=count, runs=runs, paired=summary)


def main(work, output):
    if not __debug__:
        raise RuntimeError("validation requires assertions")
    torch.set_num_threads(1)
    kernels, symbols = load_kernels(output.parent)
    buffers, refs = zip(*(prepare(kernels["original"], i) for i in (0, 1)))
    for k in kernels.values():
        for args in buffers:
            k(*args)
    buffers = model_weights(buffers)
    cases = [(*args, 1, 32, 64, 1., 20.) for args in buffers]
    native, jit, cls, policies = load_host(work)
    calls, verified = {}, {}
    for name, kernel in kernels.items():
        address = ctypes.cast(kernel.adapter.lib.call, ctypes.c_void_p).value
        launch = native.make_launcher(address, buffers)
        calls[name], _ = bind(jit, cls, policies[1], cases[0], launch)
        verified[name] = validate(calls[name], cases, refs)
    assert verified["original"] == verified["hoisted"]
    timings = bench(calls, cases)
    for name, call in calls.items():
        assert validate(call, cases, refs) == verified[name]
    result = dict(arch=platform.machine(), glibc=os.confstr("CS_GNU_LIBC_VERSION"), tilelang=tilelang.__version__,
                  source_sha256=DIGEST, symbols=symbols, arm_flags=ARM_FLAGS, checks=verified, **timings)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(symbols=symbols, paired=timings["paired"])))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]))
