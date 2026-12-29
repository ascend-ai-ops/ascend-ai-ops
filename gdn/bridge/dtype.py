"""Compare validated dtype reuse with the retained BF16 prefix matcher."""
import hashlib
import inspect
from pathlib import Path
import subprocess
import sys

import torch
from triton._C import libtriton

from join import HERE, STREAMS, Target, main, prepared
from build import build, fetch
from hotquery import GRID, HotQuery
from lookup import paired, window
from replay import digest


PATCH = HERE / "triton-dtype.patch"
API = ("native_bind_tensor_dtypes", "native_match_dtype_prefix")


def check(plan, fn, backend, binder, args, kwargs, bound, specialization, options, key):
    # Inspect the actual second-call plan. Do not launch changed signatures.
    env = inspect.getclosurevars(plan).nonlocals
    match, prefix = env["match"], env["prefix"]
    assert match.__name__ == API[1]
    rules, dtypes = match.__self__
    assert rules is prefix and len(rules) == 6
    assert all(type(dt) is torch.dtype and dt is x.dtype for x, dt in zip(args, dtypes))
    bind = libtriton.native_bind_tensor_dtypes
    assert bind(prefix, (torch.float16, *dtypes[1:])) is None
    kind, const, expected = prefix[0]
    flipped = ((kind, not const, expected), *prefix[1:])
    assert bind(flipped, dtypes) is None and not match(backend, args, flipped)
    assert bind(prefix, (None, *dtypes[1:])) is None

    kernels = fn.device_caches[0][0]
    assert plan(args, kwargs, {}) is None
    assert plan((args[0].half(), *args[1:]), kwargs, kernels) is None
    assert plan((*args[:2], args[2].detach(), *args[3:]), kwargs, kernels) is None
    assert plan((*args[:8], True, *args[9:]), kwargs, kernels) is None
    assert plan(args, dict(kwargs, OUTPUT_RAW_BETA=True), kernels) is None

    seen = []
    fresh = []
    for i, x in enumerate(args[:6]):
        t = torch.empty_like(x)
        if type(x) is torch.nn.Parameter:
            t = torch.nn.Parameter(t, False)
        addr = t.data_ptr()
        assert addr != x.data_ptr()

        def pointer(index=i, address=addr):
            seen.append(index)
            return address

        t.data_ptr = pointer
        fresh.append(t)
    current = (*fresh, *args[6:8], 17, -0.0, 19.5)
    kernel, values = plan(current, kwargs, kernels)
    assert kernel is kernels[key] and len(values) == len(bound)
    assert all(a is b for a, b in zip(current, values))
    assert seen == list(range(6))

    def fail():
        raise ValueError("invalid weight pointer")

    fresh[2].data_ptr = fail
    try:
        plan(current, kwargs, kernels)
    except ValueError as exc:
        assert str(exc) == "invalid weight pointer"
    else:
        raise AssertionError("lost data_ptr exception")
    return dict(dtypes=[str(dt) for dt in dtypes], pointer_order=seen[:6],
                rejected=["dtype", "const", "non_dtype", "kind", "bool", "raw_beta", "empty_cache"],
                pointer_exception="ValueError")


def diagnostic(query, run, cases):
    ns = []

    def invoke(args, stream):
        outputs = run.invoke(args, stream)
        entry, start, end, get, got, hit = query.clock.read()
        assert entry < start < end < get < got < hit
        ns.append(end - start)
        return outputs

    initial = torch.full((32, 128, 128), 1. / 128, dtype=torch.float64)
    with query.probe():
        for args, stream in zip(cases, STREAMS):
            run.invoke(args, stream)
        _, outputs = window(invoke, cases, initial, 2)
    assert sys.monitoring.get_tool(sys.monitoring.PROFILER_ID) is None
    assert [digest(*out) for out in outputs] == [x["result_sha256"] for x in run.info["checks"]]
    return dict(sites=query.sites, native_ns=ns)


def compare(work, path, native, io, replay, cases):
    subprocess.run(["git", "apply", GRID], cwd=work / "vllm", check=True)
    stub = Target(io.unpack, replay)
    setup = (work, path, native, stub, cases, True)
    guards = []

    def guard(plan, *args):
        guards.append((plan.__code__, check(plan, *args)))

    with prepared(*setup, policy_file="prefix.py") as base:
        base_query = HotQuery(io)
        with prepared(*setup, guard=guard, guard_api=API) as candidate:
            (code, checks), = guards
            base.info["diagnostic"] = diagnostic(base_query, base, cases)
            candidate.info["diagnostic"] = diagnostic(HotQuery(io, code), candidate, cases)
            result = paired(stub, io, cases, base, candidate, "dtype")
            result.update(guards=checks, patch_sha256=hashlib.sha256(PATCH.read_bytes()).hexdigest(),
                          grid_sha256=hashlib.sha256(GRID.read_bytes()).hexdigest())
            return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("validation requires assertions")
    work = Path(sys.argv[1]).resolve()
    fetch(work, "triton")
    build(work, dtype=True)
    main(work, Path(sys.argv[2]), compare)
