"""Run the released Ascend JIT and C++ argument packet into the A2 CPU model."""
from contextlib import ExitStack, contextmanager
import cProfile
import ctypes as ct
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from time import perf_counter_ns
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
import triton
from triton._C import libtriton
from triton.backends.ascend import block_batching
from triton.backends.ascend.compiler import AscendBackend
from triton.backends.compiler import GPUTarget
from triton.runtime import jit

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "ascendc")]
from build import ARM_FLAGS, SOURCES
from lower import FILE, tl
from replay import advance, build, data, digest, gate_reference
from timing import measure

STREAMS = (17, 23, 23, 17)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def packet(work):
    src = work / "triton"
    target = work / "_gdn_packet.so"
    includes = subprocess.check_output([sys.executable, "-m", "pybind11", "--includes"], text=True).split()
    subprocess.run(["g++", "-std=c++17", "-O3", "-shared", "-fPIC", "-fvisibility=hidden", *ARM_FLAGS,
                    *includes, "-I", src / "python/src", "-I", src / "third_party/ascend/backend/launcher_src",
                    HERE / "packet.cc", "-o", target], check=True)
    return load("_gdn_packet", target)


class Target:
    _initialization_complete = True
    function = packed_metadata = None

    def __init__(self, unpack, replay):
        self.unpack, self.replay = unpack, replay
        self.launches = []
        self.stream = 0

    def launch_metadata(self, grid, stream, *values):
        return None

    def run(self, x, y, z, stream, function, packed, metadata, enter, leave, *values):
        assert self.stream == stream, (self.stream, stream)
        # Released Triton forwards empty HookChain objects even with no profiler.
        assert enter is triton.knobs.runtime.launch_enter_hook and not enter.calls
        assert leave is triton.knobs.runtime.launch_exit_hook and not leave.calls
        g, beta, w, a, b, d = values[:6]
        assert all(u is v for u, v in zip((w, a, b, d), self.current))
        n = len(a)
        assert (x, y, z) == ((n + 7) // 8, 1, 1)
        assert values[11:] == (False, 32, 8, 1, True)
        args = self.unpack(*values)
        assert args[6:] == (1, 32, n, 1., 20., 1)
        assert all(t.device.type == "cpu" and t.is_contiguous() for t in values[:6])
        assert [t.dtype for t in values[:6]] == [torch.float32, torch.bfloat16] * 2 + [torch.bfloat16, torch.float32]
        assert g.shape == beta.shape == (1, n, 32) and w.shape == d.shape == (32,)
        assert a.shape == b.shape == (n, 32) and 1 <= n <= 64
        assert args[:6] == tuple(t.data_ptr() for t in values[:6])
        assert len(set(args[:6])) == 6
        # Translate from Triton output-first order to the A2 input-first order.
        counters = (ct.c_uint64 * 4)()
        assert self.replay(*args[2:6], *args[:2], n, counters) == 0
        self.launches.append(dict(rows=n, stream=stream, triton_programs=x,
                                  tilelang_blocks=self.replay.blocks(n), counters=list(counters)))


@contextmanager
def prepared(work, candidate, native, stub, cases, change, *, policy_file="block_batching.py", guard=None,
             count_dispatch=False, profile_extra=(), guard_api=("native_match_ordered", "native_match_ordered")):
    start = perf_counter_ns()
    fake_driver = NS(active=NS(get_current_device=lambda: 0, get_current_stream=lambda dev: stub.stream,
                               get_current_target=lambda: GPUTarget("npu", "Ascend910B2", 0)))
    with ExitStack() as stack:
        # Use the release driver interface without querying a real NPU.
        stack.enter_context(patch.object(jit, "driver", fake_driver))
        stack.enter_context(patch.object(torch, "npu", NS(is_current_stream_capturing=lambda: False), create=True))
        stack.enter_context(patch.object(triton.compiler, "CompiledKernel", Target))
        if change:
            policy = load("triton.backends.ascend.gdn_" + Path(policy_file).stem,
                          work / "triton/third_party/ascend/backend" / policy_file)
            binding = policy._make_warm_binding
            if guard is not None:
                export, _ = guard_api
                stack.enter_context(patch.object(libtriton, export, getattr(native, export), create=True))
                def binding(*args):
                    plan = policy._make_warm_binding(*args)
                    guard(plan, *args)
                    return plan
            stack.enter_context(patch.object(block_batching, "_make_warm_binding", binding))
            stack.enter_context(patch.object(libtriton, "native_match_tensor_prefix",
                                             native.native_match_tensor_prefix, create=True))
            for module in (jit, libtriton):
                stack.enter_context(patch.object(module, "native_specialize_impl", native.native_specialize_impl))
        imports = {"vllm.triton_utils": NS(tl=tl, triton=triton),
                   "vllm_ascend.ops.triton.triton_utils": NS(get_vectorcore_num=lambda: 48)}
        with patch.dict(sys.modules, imports):
            mod = load("joined_gate", candidate)
        fn = mod.fused_gdn_gating_kernel
        # Let the original create_binder build the backend, handler, scalar
        # policy and caches. Substitute the target only at the compile boundary.
        kernels, keys, _, backend, binder = fn.device_caches[0]
        assert type(backend) is AscendBackend
        keys["block_auto_vector_cores"] = 48
        def prepare(key, signature, *rest, **kwargs):
            assert signature["a"] == "*bf16" and signature["g"] == "*fp32"
            assert signature["dt_bias"] == "*fp32"
            kernels[key] = stub
            return stub
        stack.enter_context(patch.object(fn, "_do_compile", prepare))
        def invoke(args, stream):
            stub.current, stub.stream = args, stream
            return mod.fused_gdn_gating_patch(*args)
        # First call installs the executable, second binds the plan.
        cold = dict(setup=perf_counter_ns() - start)
        for phase in ("install_and_launch", "plan_and_launch"):
            start = perf_counter_ns()
            invoke(cases[0], 1)
            cold[phase] = perf_counter_ns() - start
        assert len(kernels) == 1 and len(stub.launches) == 2
        stub.launches.clear()
        profiler = cProfile.Profile()
        profiler.enable()
        outputs = [invoke(args, stream) for args, stream in zip(cases, STREAMS)]
        profiler.disable()
        matcher = guard_api[1] if guard is not None else "native_match_tensor_prefix"
        counts = {key: sum(e.callcount for e in profiler.getstats() if key in
                          (e.code if isinstance(e.code, str) else e.code.co_name))
                  for key in (matcher, "compute_cache_key", *profile_extra)}
        if count_dispatch:
            for name in ("__getitem__", "run"):
                code = getattr(fn, name).__code__
                counts[name] = sum(e.callcount for e in profiler.getstats() if e.code is code)
        print(dict(patched=change, counts=counts, launches=stub.launches), flush=True)
        assert counts[matcher] == (4 if change else 0)
        assert counts["compute_cache_key"] == (0 if change else 4)
        assert len(kernels) == 1 and len(stub.launches) == 4
        checks = []
        for i, (args, (g, beta)) in enumerate(zip(cases, outputs)):
            if i % 2 == 0:
                state = reference = torch.full((32, 128, 128), 1. / 128, dtype=torch.float64)
                offset = 0
            ref = gate_reference(args)
            readout, state = advance(g[0], beta[0], state, offset)
            expected, reference = advance(*ref, reference, offset)
            offset += len(args[1])
            assert torch.equal(beta[0], ref[1])
            for got, want in ((g[0].double(), ref[0]), (readout, expected), (state, reference)):
                torch.testing.assert_close(got, want, atol=3e-6, rtol=3e-6)
            checks.append(dict(input_sha256=digest(*args), result_sha256=digest(g[0], beta[0], readout, state)))
        info = dict(profile=counts, launches=stub.launches, checks=checks, cache_entries=len(kernels),
                    cold_wall_ns=cold)
        stub.launches = []
        yield NS(invoke=invoke, info=info, backend=backend, binder=binder,
                 wrapper=mod.fused_gdn_gating_patch, kernel=fn)
        assert len(kernels) == 1


def main(work, output, compare=None):
    start = perf_counter_ns()
    torch.set_num_threads(1)
    arch = platform.machine()
    manifest = json.loads((HERE.parent / "evidence" / arch / "ascendc.json").read_text())
    native = load("_gdn_native", work / "_gdn_native.so")
    loaded = perf_counter_ns()
    io = packet(work)
    packed = perf_counter_ns()
    path = work / "vllm" / FILE
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SOURCES["vllm"]["sha256"][FILE]
    subprocess.run(["git", "apply", HERE.parent / "ascend-grid.patch"], cwd=work / "vllm", check=True)
    cases = []
    for i, rows in enumerate((64, 1, 17, 1)):
        w, a, b, d = data(rows, i % 2)
        cases.append((torch.nn.Parameter(w, False), a, b, torch.nn.Parameter(d, False)))
    assert len({x.data_ptr() for case in cases for x in case}) == 16
    result = dict(arch=arch, backend=importlib.metadata.version("triton-ascend"),
                  commit=os.getenv("GITHUB_SHA"), run=os.getenv("GITHUB_RUN_ID"),
                  torch=torch.__version__, python=platform.python_version(), tilelang=manifest["version"],
                  target="Ascend910B2", device_compile=False,
                  clocks=dict(cpu="thread_time_ns", wall="perf_counter_ns"),
                  live_sha256=manifest["live"]["sha256"], device=False, simulated_streams=True)
    with tempfile.TemporaryDirectory() as tmp:
        ready = perf_counter_ns()
        replay = build(HERE / arch, Path(tmp), "live", manifest["live"])
        result["cold_wall_ns"] = dict(init_and_native_load=loaded - start, packet_build_load=packed - loaded,
                                      fixture=ready - packed, replay_build_load=perf_counter_ns() - ready)
        if compare is not None:
            result.update(compare(work, path, native, io, replay, cases))
        else:
            for name in ("stock", "prefix"):
                stub = Target(io.unpack, replay)
                with prepared(work, path, native, stub, cases, name == "prefix") as run:
                    result[name] = run.info
                    run.info["hot"] = measure(stub, io, run.invoke, cases, STREAMS, run.info["checks"],
                                              run.backend, run.binder, name == "prefix")
            for field in ("checks", "launches"):
                assert result["stock"][field] == result["prefix"][field]
    output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("validation requires assertions")
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]))
