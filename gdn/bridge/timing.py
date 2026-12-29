"""Exclusive hot intervals for the already validated, single-threaded BF16 bridge."""
import ctypes as ct
from contextlib import contextmanager
import sys
from time import perf_counter_ns, thread_time_ns

import torch
from triton.backends.ascend import block_batching
from triton.runtime import jit

from replay import advance, digest


@contextmanager
def probe(backend, binder, prefix, stamps):
    # Local CPython 3.12 events preserve binder identity and the installed plan.
    # The prefix lookup includes both specialization guards and kernels.get().
    if prefix:
        lookup, = (c for c in block_batching._make_warm_binding.__code__.co_consts
                   if getattr(c, "co_name", None) == "lookup")
        spans = {lookup: "lookup"}
    else:
        spans = {binder.__code__: "binder", jit.compute_cache_key.__code__: "key"}
    entry = backend.jit_run.__code__
    monitor = sys.monitoring
    tool = monitor.PROFILER_ID
    start, stop = monitor.events.PY_START, monitor.events.PY_RETURN

    def begin(code, offset):
        now = thread_time_ns()
        stamps["backend" if code is entry else spans[code]] = now

    def end(code, offset, result):
        now = thread_time_ns()
        name = spans[code]
        stamps[name] = now - stamps[name]

    monitor.use_tool_id(tool, "gdn")
    try:
        monitor.register_callback(tool, start, begin)
        monitor.register_callback(tool, stop, end)
        monitor.set_local_events(tool, entry, start)
        for code in spans:
            monitor.set_local_events(tool, code, start | stop)
        yield
    finally:
        for code in (entry, *spans):
            monitor.set_local_events(tool, code, 0)
        for event in (start, stop):
            monitor.register_callback(tool, event, None)
        monitor.free_tool_id(tool)


def split(t, begin, returned, done):
    # No child interval is also counted in its parent. The JIT residual
    # includes dispatch, metadata, tail and any unmeasured cache operations.
    binding = {k: t.get(k, 0) for k in ("binder", "key", "lookup")}
    parts = dict(frontend=t["backend"] - begin, **binding,
                 jit_other=t["launch"] - t["backend"] - sum(binding.values()),
                 packet=t["packet"], adapter=t["ready"] - t["launch"] - t["packet"],
                 replay=t["finish"] - t["ready"], unassigned=returned - t["finish"],
                 consume=done - returned)
    assert min(parts.values()) >= 0 and sum(parts.values()) == done - begin
    return parts


def measure(stub, io, invoke, cases, streams, checks, backend, binder, prefix, *, frontend=None):
    counters = (ct.c_uint64 * 4)()
    stamps = {}

    # Same JIT, hooks, arguments and synchronous model. Do not time the
    # validation fixture's Python assertions, counters export or digest.
    def launch(x, y, z, stream, function, packed, metadata, enter, leave, *values):
        args = io.unpack(*values)
        if stub.replay(*args[2:6], *args[:2], args[8], counters):
            raise RuntimeError("A2 CPU replay failed")

    def traced(x, y, z, stream, function, packed, metadata, enter, leave, *values):
        stamps["launch"] = thread_time_ns()
        args, stamps["packet"] = io.timed_unpack(*values)
        stamps["ready"] = thread_time_ns()
        status = stub.replay(*args[2:6], *args[:2], args[8], counters)
        stamps["finish"] = thread_time_ns()
        if status:
            raise RuntimeError("A2 CPU replay failed")

    initial = torch.full((32, 128, 128), 1. / 128, dtype=torch.float64)

    def windows(diagnostic):
        stub.run = traced if diagnostic and frontend is None else launch
        # Settle the changed instrumentation before reading the two outer clocks.
        for args, stream in zip(cases, streams):
            invoke(args, stream)
        samples = []
        for _ in range(5):
            outputs = []
            for i, (args, stream) in enumerate(zip(cases, streams)):
                if i % 2 == 0:
                    state, offset = initial, 0
                stamps.clear()
                wall = perf_counter_ns()
                begin = thread_time_ns()
                g, beta = invoke(args, stream)
                returned = thread_time_ns()
                readout, state = advance(g[0], beta[0], state, offset)
                done = thread_time_ns()
                elapsed = perf_counter_ns() - wall
                sample = dict(case=i, gate_ns=returned - begin, total_ns=done - begin, wall_ns=elapsed)
                if diagnostic and frontend is not None:
                    sample["parts_ns"] = frontend.split(begin, returned, done)
                elif diagnostic:
                    sample["parts_ns"] = split(stamps, begin, returned, done)
                    assert (stamps["lookup"] > 0 if prefix else min(stamps["binder"], stamps["key"]) > 0)
                samples.append(sample)
                offset += len(args[1])
                outputs.append((g[0], beta[0], readout, state))
            if frontend is not None:
                # All eight retained output buffers must be independent.
                assert len({x.data_ptr() for out in outputs for x in out[:2]}) == 2 * len(outputs)
        hashes = [digest(*out) for out in outputs]
        assert hashes == [c["result_sha256"] for c in checks]
        return dict(samples=samples, result_sha256=hashes)

    with (frontend.probe() if frontend is not None else probe(backend, binder, prefix, stamps)):
        diagnostic = windows(True)
    return dict(diagnostic=diagnostic, unprobed=windows(False))
