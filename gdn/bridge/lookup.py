"""Paired BF16 requests with the existing prefix plan and an ordered native guard."""
import ctypes as ct
import hashlib
from pathlib import Path
import sys
from time import perf_counter_ns, thread_time_ns

import torch

from join import HERE, STREAMS, Target, main, prepared
from build import build, fetch
from replay import advance, digest


def guard(plan, fn, backend, binder, args, kwargs, bound, specialization, options, key):
    # Exercise the plan made by the release's second call. Never launch a
    # changed signature against the CPU model's fixed buffer layout.
    assert plan.__name__ == "ordered_lookup"
    kernels = fn.device_caches[0][0]
    assert plan(args, kwargs, {}) is None
    assert plan(args, dict(reversed(kwargs.items())), kernels) is None
    assert plan(args, dict(kwargs, OUTPUT_RAW_BETA=True), kernels) is None
    assert plan(args, dict(kwargs, debug=not kwargs["debug"]), kernels) is None
    assert plan((args[0].half(), *args[1:]), kwargs, kernels) is None
    assert plan((*args[:8], True, *args[9:]), kwargs, kernels) is None
    assert plan((*args[:8], 1 << 31, *args[9:]), kwargs, kernels) is None
    current = (*args[:8], 17, -0.0, 19.5)
    kernel, values = plan(current, kwargs, kernels)
    assert kernel is kernels[key] and len(values) == len(bound)
    assert all(a is b for a, b in zip(current, values))

    def fail():
        raise ValueError("invalid weight pointer")
    weight = torch.nn.Parameter(args[2].detach(), False)
    weight.data_ptr = fail
    try:
        plan((*args[:2], weight, *args[3:]), kwargs, kernels)
    except ValueError as exc:
        assert str(exc) == "invalid weight pointer"
    else:
        raise AssertionError("lost data_ptr exception")


def window(invoke, cases, initial, cycles):
    # One entry per case. Sum times only inside the gate and advance boundaries.
    elapsed = [[0, 0, 0] for _ in cases]
    for _ in range(cycles):
        outputs = []
        for i, (args, stream) in enumerate(zip(cases, STREAMS)):
            if i % 2 == 0:
                state, offset = initial, 0
            wall = perf_counter_ns()
            start = thread_time_ns()
            g, beta = invoke(args, stream)
            returned = thread_time_ns()
            readout, state = advance(g[0], beta[0], state, offset)
            done = thread_time_ns()
            duration = perf_counter_ns() - wall
            elapsed[i][0] += returned - start
            elapsed[i][1] += done - start
            elapsed[i][2] += duration
            offset += len(args[1])
            outputs.append((g[0], beta[0], readout, state))
    return elapsed, outputs


def paired(stub, io, cases, base, candidate, label):
    for field in ("checks", "launches"):
        assert base.info[field] == candidate.info[field]
    expected = [x["result_sha256"] for x in base.info["checks"]]
    counters = (ct.c_uint64 * 4)()

    def launch(x, y, z, stream, function, packed, metadata, enter, leave, *values):
        args = io.unpack(*values)
        if stub.replay(*args[2:6], *args[:2], args[8], counters):
            raise RuntimeError("A2 CPU replay failed")

    stub.run = launch
    initial = torch.full((32, 128, 128), 1. / 128, dtype=torch.float64)
    paths = {"prefix": base.invoke, label: candidate.invoke}
    assert sys.getprofile() is None and base.backend is not candidate.backend
    for invoke in paths.values():
        window(invoke, cases, initial, 1)
    pairs = []
    cycles = 4
    final = {}
    for i in range(12):
        order = list(paths) if i % 2 == 0 else list(reversed(paths))
        sample = {"order": order}
        for name in order:
            sample[name], outputs = window(paths[name], cases, initial, cycles)
            if i == 11:
                final[name] = outputs
            del outputs
        pairs.append(sample)
    for outputs in final.values():
        assert [digest(*out) for out in outputs] == expected
    inputs = {t.untyped_storage().data_ptr() for args in cases for t in args}
    storage = {t.untyped_storage().data_ptr() for outputs in final.values() for out in outputs for t in out[:2]}
    assert len(storage) == 16 and storage.isdisjoint(inputs)
    return {"prefix": base.info, label: candidate.info, "cycles": cycles, "pairs": pairs,
            "columns": ["gate_ns", "total_ns", "wall_ns"], "result_sha256": expected,
            "independent_outputs": len(storage)}


def compare(work, path, native, io, replay, cases):
    # Both installations share the target and its current stream. The first
    # closure has already bound prefix.py before the second policy is installed.
    stub = Target(io.unpack, replay)
    setup = (work, path, native, stub, cases, True)
    with (prepared(*setup, policy_file="prefix.py") as base,
          prepared(*setup, guard=guard) as candidate):
        result = paired(stub, io, cases, base, candidate, "ordered")
        result["patch_sha256"] = hashlib.sha256((HERE / "triton-lookup.patch").read_bytes()).hexdigest()
        return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("validation requires assertions")
    work = Path(sys.argv[1]).resolve()
    fetch(work, "triton")
    build(work, lookup=True)
    main(work, Path(sys.argv[2]), compare)
