# SPDX-License-Identifier: Apache-2.0
"""Time the released Ascend JIT through V2 prepare_attn up to an empty launch."""
from contextlib import ExitStack
import cProfile
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
from statistics import median
import sys
import tempfile
from time import perf_counter_ns, thread_time_ns
from types import SimpleNamespace as NS
from unittest.mock import patch

import fixture
from fixture import torch, joined
import triton
from triton.backends.ascend.compiler import AscendBackend
from triton.backends.compiler import GPUTarget
from triton.runtime import jit


class Target:
    _initialization_complete = True
    function = packed_metadata = None

    def launch_metadata(self, grid, stream, *values):
        return None

    def run(self, x, y, z, stream, function, packed, metadata, enter, leave, *values):
        # No synchronization, Tensor reads, CPU arithmetic or recording in timed launches.
        pass


def observe(self, x, y, z, stream, function, packed, metadata, enter, leave, *values):
    # Reconstruct the CPU result from the JIT's outgoing arguments, not its
    # caller. The interpreter's arithmetic was already checked in the parent.
    assert (x, y, z, stream) == (1, 1, 1, 0)
    assert enter is triton.knobs.runtime.launch_enter_hook and not enter.calls
    assert leave is triton.knobs.runtime.launch_exit_hook and not leave.calls
    case, tag = self.case, self.tag
    ctx, data = case.obj.ctx, case.data
    tensors = [[list(t.shape), str(t.dtype)] for t in values if isinstance(t, torch.Tensor)]
    case.events.append(dict(name=tag, tensors=tensors))
    if tag in ("align", "joined"):
        if tag == "align":
            ptrs, seq, aligned, stride, step, n, maximum, slots, block = values
            assert (stride, step, n, maximum, slots, block) == (256, 1, 1, 4, 1, 128)
        else:
            ptrs, seq, query, aligned, states, boundaries, lengths, block = values
            assert block == 128
        assert ptrs is ctx.aligned_index_block_table_ptrs and seq is data.batch.seq_lens
        assert aligned is ctx.aligned_state_indices and ptrs.item() == data.tables[1].data_ptr()
        page = int(data.tables[1][0, max((seq.item() - 1) // block, 0)])
        aligned.numpy()[0, 0, 0] = page
        if tag == "align":
            return
    else:
        assert tag == "inputs"
        source, query, states, boundaries, lengths, rows, pad = values
        assert (rows, pad) == (1, 0) and source.data_ptr() == ctx.aligned_state_indices.data_ptr()
        page = source.item()
    assert query is data.batch.query_start_loc
    assert [t.data_ptr() for t in (states, boundaries, lengths)] == case.obj.addresses
    start, end = query.tolist()
    states.numpy()[0] = page
    boundaries.numpy()[:2] = (start, end)
    lengths.numpy()[:2] = (start, end - start)


def invoke(case):
    return case.obj.state.prepare_attn(*case.args)["gdn"]


def install(fn, case, tag, stack):
    assert isinstance(fn, jit.JITFunction)
    kernels, keys, _, backend, _ = fn.device_caches[0]
    assert type(backend) is AscendBackend and not kernels
    keys["block_auto_vector_cores"] = 48
    target = Target()
    target.case, target.tag = case, tag

    def substitute(key, signature, *args, **kwargs):
        assert not kernels, "unexpected second specialization for a fixed request"
        target.signature = dict(signature)
        kernels[key] = target
        return target

    stack.enter_context(patch.object(fn, "_do_compile", substitute))
    return kernels, target


def check(case):
    obj = case.obj
    case.events = []
    for t in obj.buffers:
        t.fill_(-71)
    obj.ctx.aligned_state_indices.fill_(-27)
    with patch.object(Target, "run", observe), fixture.Writes(obj.buffers) as writes:
        meta = invoke(case)
    assert [e["name"] for e in case.events] == list(case.kernels)
    assert writes.counts == ({"copy_": 3, "sub": 1} if case.label == "original" else {}), writes.counts
    assert meta.gdn_num_reqs == meta.gdn_graph_rows == meta.num_decode_tokens == 1
    assert meta.gdn_seq_lens.data_ptr() == case.data.batch.seq_lens.data_ptr()
    decode = meta.non_spec_decode_metadata
    conv = decode.causal_conv1d
    state = case.backend._normalize_causal_cache_indices(conv.cache_indices)
    rec = case.backend._flatten_recurrent_state_indices(meta.non_spec_state_indices_tensor, meta.num_decode_tokens)
    q, lengths = conv.query_start_loc, decode.actual_seq_lengths
    assert q is meta.non_spec_query_start_loc
    assert [v.data_ptr() for v in (state, q, lengths)] == obj.addresses and rec.data_ptr() == state.data_ptr()
    assert rec.tolist() == state.tolist() == case.data.expected["state"]
    assert obj.ctx.aligned_state_indices.flatten().tolist() == [state.item(), -27, -27, -27]
    assert q.tolist() == case.data.expected["query"] and lengths.tolist() == case.data.expected["lengths"]
    assert all(t[n:].eq(-71).all() for t, n in zip(obj.buffers, (1, 2, 2), strict=True))
    for kernels, target in case.targets.values():
        assert list(kernels.values()) == [target]
    return dict(events=case.events, host_writes=dict(writes.counts), state=state.tolist(), query=q.tolist(),
                lengths=lengths.tolist(), stable_addresses=True, untouched_suffix=True,
                signatures={tag: target.signature for tag, (_, target) in case.targets.items()})


def profile(case):
    profiler = cProfile.Profile()
    profiler.runcall(invoke, case)
    entries = profiler.getstats()
    counts = {name: sum(e.callcount for e in entries if name in
                   (e.code if isinstance(e.code, str) else e.code.co_name))
              for name in ("native_specialize_impl", "compute_cache_key", "_run_jit_tail", "substitute")}
    counts["launches"] = sum(e.callcount for e in entries if e.code is Target.run.__code__)
    assert counts["launches"] == len(case.kernels) and not counts["substitute"], counts
    return counts


def window(case, n):
    wall0, cpu0 = perf_counter_ns(), thread_time_ns()
    for _ in range(n):
        invoke(case)
    cpu, wall = thread_time_ns() - cpu0, perf_counter_ns() - wall0
    return dict(cpu_ns=cpu / n, wall_ns=wall / n)


def paired(cases):
    windows = []
    n = 256
    order = ("split", "joined")
    gc.collect()
    gc.disable()
    try:
        for i in range(8):
            windows.append({k: window(cases[k], n) for k in (order if i % 2 == 0 else order[::-1])})
    finally:
        gc.enable()
    result = {}
    for key in ("cpu_ns", "wall_ns"):
        split = [w["split"][key] for w in windows]
        fused = [w["joined"][key] for w in windows]
        delta = [a - b for a, b in zip(split, fused, strict=True)]
        result[key] = dict(split=median(split), joined=median(fused), saved=median(delta),
                           fraction=median(d / a for d, a in zip(delta, split, strict=True)),
                           wins=sum(d > 0 for d in delta))
    return dict(calls_per_window=n, runs=windows, paired=result)


@torch.inference_mode()
def main(work, out):
    version = importlib.metadata.version("triton-ascend")
    assert __debug__ and version == "3.6.0.post3" and os.environ["TRITON_INTERPRET"] == "0"
    torch.set_num_threads(1)
    target = GPUTarget("npu", "Ascend910B2", 0)
    driver = NS(active=NS(get_current_device=lambda: 0, get_current_stream=lambda device: 0,
                          get_current_target=lambda: target))
    arch = platform.machine()
    reference = fixture.ALIGNED / "evidence" / arch / "aligned.json"
    accepted = json.loads(reference.read_text())
    assert accepted["all_steps_match"] and accepted["pins"] == joined.PIN and accepted["arch"] == arch
    assert accepted["patch"] == hashlib.sha256((fixture.ALIGNED / "aligned.patch").read_bytes()).hexdigest()
    with ExitStack() as stack:
        stack.enter_context(patch.object(jit, "driver", driver))
        stack.enter_context(patch.object(torch, "npu", NS(is_current_stream_capturing=lambda: False), create=True))
        stack.enter_context(patch.object(triton.compiler, "CompiledKernel", Target))
        cases = fixture.routes(work)
        data = cases["split"].data
        assert data.prior == accepted["prior"]
        cold, checks, profiles = {}, {}, {}
        for name, case in cases.items():
            start = thread_time_ns()
            case.targets = {tag: install(fn, case, tag, stack) for tag, fn in case.kernels.items()}
            setup = thread_time_ns() - start
            if name != "original":
                cold[name] = dict(cache_setup_cpu_ns=setup, first_dispatch=window(case, 1))
            checks[name] = check(case)
            if name != "original":
                window(case, 32)
                profiles[name] = profile(case)
        assert checks["joined"]["events"][0]["tensors"] == accepted["launches"][0]["tensors"]
        samples = paired(cases)
        for name in ("split", "joined"):
            assert check(cases[name]) == checks[name]
    record = dict(arch=arch, backend=version, python=platform.python_version(), torch=torch.__version__,
                  target=target.arch, device_runtime=False, device_compile=False, interpreter=False,
                  driver="stub", timed_target="empty", capture="assumed", mode="FULL",
                  source_sha256=hashlib.sha256(reference.read_bytes()).hexdigest(), graph_sha256=data.prior,
                  input=data.record, batch_pins=fixture.BATCH_PINS, checks=checks, cold=cold,
                  warmup_calls=32, profile_one_hot_call=profiles, **samples)
    (out / "host.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(arch=arch, paired=samples["paired"], profiles=profiles)), flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp), Path(sys.argv[1]))
