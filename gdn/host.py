"""Exercise the Ascend hot call path and consume the actual TileLang C outputs."""
import cProfile
import ctypes
import hashlib
import json
from pathlib import Path
import platform
import re
from statistics import median
import sys
from time import perf_counter_ns, thread_time_ns

import torch
import tilelang
import tilelang.cpu.language as T

from ascend_host import bind, load_host, TILES
from build import ARM_FLAGS, SOURCES
from inputs import inputs


@tilelang.jit(target="c", execution_backend="cython", compile_flags=["-O3", *ARM_FLAGS])
def gate(rows, heads):
    @T.prim_func
    def compute(
        G: T.Tensor((rows, heads), "float32"),
        Y: T.Tensor((rows, heads), "float32"),
        LogW: T.Tensor((heads,), "float32"),
        A: T.Tensor((rows, heads), "float32"),
        B: T.Tensor((rows, heads), "float32"),
        Bias: T.Tensor((heads,), "float32"),
    ):
        with T.Kernel(rows) as i:
            for j in T.serial(heads):
                x = A[i, j] + Bias[j]
                sp = T.if_then_else(x <= 20., T.log(1. + T.exp(x)), x)
                G[i, j] = -T.exp(LogW[j]) * sp
                Y[i, j] = 1. / (1. + T.exp(-B[i, j]))
    return compute


def digest(*values):
    return hashlib.sha256(b"".join(x.numpy().tobytes() for x in values)).hexdigest()


def consume(g, beta):
    # A normalized query/key per step and head. Maintain [head,value,key].
    # Validate recurrence outside timing, in double precision on both paths.
    i = torch.arange(64 * 32 * 128).view(64, 32, 128)
    k = torch.nn.functional.normalize(((i * 7) % 127 - 63).double(), dim=-1)
    q = torch.roll(k, 3, -1)
    v = ((i * 23) % 83 - 41).double() / 64
    state = torch.full((32, 128, 128), 1. / 128, dtype=torch.float64)
    outputs = []
    for t in range(64):
        state *= g[t].double().exp()[:, None, None]
        key = k[t, :, :, None]
        delta = beta[t, :, None].double() * (v[t] - (state @ key).squeeze(-1))
        state += delta.unsqueeze(-1) * key.transpose(1, 2)
        outputs.append((state @ q[t, :, :, None]).squeeze(-1))
    return torch.stack(outputs), state


def prepare(kernel, phase):
    data = inputs(64, 32, phase)
    w, a, b, bias = (x.double() for x in data)
    g = -w.exp() * torch.nn.functional.softplus(a + bias, threshold=20)
    y = torch.sigmoid(b)
    args = (torch.empty_like(data[1]), torch.empty_like(data[2]), *data)
    assert all(x.dtype == torch.float32 and x.is_contiguous() and x.device.type == "cpu" for x in args)
    kernel(*args)  # checked public entry before using this private C ABI
    return args, (g, y, *consume(g, y))


def validate(call, cases, refs):
    checks = []
    for args, reference in zip(cases, refs):
        g, y = args[:2]
        g.fill_(float("nan"))
        y.fill_(float("nan"))
        call(*args, **TILES)
        results = (g, y, *consume(g, y))
        errors = {}
        for label, got, expected in zip(("g", "beta", "readout", "state"), results, reference):
            torch.testing.assert_close(got.double(), expected, atol=3e-6, rtol=3e-6)
            errors[label] = (got.double() - expected).abs().max().item()
        checks.append(dict(input_sha256=digest(*args[2:6]), result_sha256=digest(*results), max_abs=errors))
    assert checks[0]["result_sha256"] != checks[1]["result_sha256"]
    return checks


def profile(call, cases):
    counts = {}
    profiler = cProfile.Profile()
    profiler.enable()
    for i in range(24):
        call(*cases[i % 2], **TILES)
    profiler.disable()
    for name in ("native_specialize_impl", "native_match_tensor_prefix", "compute_cache_key"):
        counts[name] = sum(e.callcount for e in profiler.getstats()
                           if name in (e.code if isinstance(e.code, str) else e.code.co_name))
    return counts


def measure(calls, cases):
    # The real launch target, math, buffers and workload are identical.
    runs = []
    for i in range(10):
        sample = {}
        count = 24 * 64
        for name in (list(calls) if i % 2 == 0 else list(calls)[::-1]):
            call = calls[name]
            t0, c0 = perf_counter_ns(), thread_time_ns()
            for j in range(count):
                call(*cases[j % 2], **TILES)
            cpu, wall = thread_time_ns() - c0, perf_counter_ns() - t0
            sample[name] = dict(cpu_ns=cpu / count, wall_ns=wall / count)
        runs.append(sample)
    summary = {}
    for metric in ("cpu_ns", "wall_ns"):
        base = [r["stock"][metric] for r in runs]
        candidate = [r["prefix"][metric] for r in runs]
        diff = [a - b for a, b in zip(base, candidate)]
        summary[metric] = dict(stock=median(base), prefix=median(candidate), saved=median(diff),
                               fraction=median(d / a for d, a in zip(diff, base)), wins=sum(d > 0 for d in diff))
    return dict(calls_per_window=count, runs=runs, paired=summary)


def model_weights(buffers):
    # The non-fused caller passes self.A_log and self.dt_bias as Parameters.
    return tuple(tuple(torch.nn.Parameter(x, requires_grad=False) if i in (2, 5) else x
                       for i, x in enumerate(args)) for args in buffers)


def main(work, output):
    if not __debug__:
        raise RuntimeError("validation requires Python assertions")
    torch.set_num_threads(1)
    kernel = gate(64, 32)
    code = kernel.adapter.lib_code
    (output.parent / "gate.cpp").write_text(code)
    abi = "int32_tcall(float*G,float*Y,float*LogW,float*A,float*B,float*Bias)"
    if abi not in re.sub(r"\s+", "", code):
        raise ValueError("unrecognized TileLang C ABI " + code[-550:])
    address = ctypes.cast(kernel.adapter.lib.call, ctypes.c_void_p).value
    buffers, refs = zip(*(prepare(kernel, i) for i in (0, 1)))
    native, jit, cls, policies = load_host(work)
    result = dict(arch=platform.machine(), python=platform.python_version(), torch=torch.__version__,
                  tilelang=tilelang.__version__, triton_ascend=SOURCES["triton"]["rev"],
                  arm_flags=ARM_FLAGS, kernel_sha256=hashlib.sha256(code.encode()).hexdigest())
    for kind, inputs in (("tensor", buffers), ("parameter", model_weights(buffers))):
        launch = native.make_launcher(address, inputs)
        cases = [(*args, 1, 32, 64, 1., 20.) for args in inputs]
        calls, verified, counts = {}, {}, {}
        for name, policy in zip(("stock", "prefix"), policies):
            call, backend = bind(jit, cls, policy, cases[0], launch)
            verified[name] = validate(call, cases, refs)
            counts[name] = profile(call, cases)
            calls[name] = call
        assert verified["stock"] == verified["prefix"]
        regular = kind == "parameter"
        assert counts["stock"] == dict(native_specialize_impl=288 if regular else 144,
                                       native_match_tensor_prefix=0, compute_cache_key=24 if regular else 0), counts
        assert counts["prefix"] == dict(native_specialize_impl=0, native_match_tensor_prefix=24, compute_cache_key=0), counts
        timers = measure(calls, cases)
        for name, call in calls.items():
            assert validate(call, cases, refs) == verified[name]
        result[kind] = dict(checks=verified["stock"], profile_24=counts, **timers)
        print(json.dumps(dict(kind=kind, counts=counts, paired=timers["paired"])))
    assert result["parameter"]["checks"] == result["tensor"]["checks"]
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]))
