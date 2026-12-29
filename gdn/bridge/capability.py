"""Test guarded backend class lookup on the retained, row-routed BF16 path."""
import inspect
from pathlib import Path
import subprocess
import sys
import tempfile

import torch

from join import HERE, Target, main, prepared
from active import routed_paths
from build import build, fetch
from dtype import diagnostic
from hotquery import HotQuery
from jitpath import GRID, sha
from lookup import paired


API = "native_match_capability"
FLAG = "supports_native_tensor_specialization"


def mutation(match, fresh, args, rules, mode):
    # A change during slot zero must reach the Python specialization for
    # slot one, with no retry of the first pointer or later pointer reads.
    events = []

    class Backend:
        supports_native_tensor_specialization = True

        def get_tensor_specialization(self, arg, *, align):
            assert arg is fresh[1] and not align
            events.append("fallback1")
            return "D"

    backend = Backend()
    addr = fresh[0].data_ptr()

    def read(self):
        events.append("read")
        return len(events) == 1

    def first():
        events.append("ptr0")
        if mode == "instance":
            setattr(backend, FLAG, False)
        elif mode == "dictionary":
            backend.__dict__ = {FLAG: False}
        elif mode == "class":
            setattr(Backend, FLAG, False)
        return addr

    if mode == "property":
        setattr(Backend, FLAG, property(read))
    fresh[0].data_ptr = first
    try:
        assert match(backend, (*fresh, *args[6:]), rules) is False
    finally:
        del fresh[0].data_ptr
    assert events == (["read", "ptr0", "read", "fallback1"] if mode == "property" else ["ptr0", "fallback1"])
    return events


def check(native, plan, fn, backend, binder, args, kwargs, bound, specialization, options, key):
    env = inspect.getclosurevars(plan).nonlocals
    match, rules = env["match"], env["prefix"]
    assert match is native.native_match_capability and len(rules) == 6
    # A separate template counts avoided generic lookups only during setup.
    hits = native.native_audit_capability(backend, args, rules)
    assert hits == 6
    kernels = fn.device_caches[0][0]
    assert plan(args, kwargs, {}) is None
    assert plan((args[0].half(), *args[1:]), kwargs, kernels) is None
    assert plan((*args[:8], True, *args[9:]), kwargs, kernels) is None
    assert plan(args, dict(kwargs, OUTPUT_RAW_BETA=True), kernels) is None
    fresh = []
    for x in args[:6]:
        t = torch.empty_like(x)
        if type(x) is torch.nn.Parameter:
            t = torch.nn.Parameter(t, False)
        assert t.data_ptr() != x.data_ptr()
        fresh.append(t)
    events = {}
    for mode in ("instance", "dictionary", "class", "property"):
        expected = mutation(native.native_match_tensor_prefix, fresh, args, rules, mode)
        events[mode] = mutation(match, fresh, args, rules, mode)
        assert events[mode] == expected

    seen = []
    for i, t in enumerate(fresh):
        def pointer(index=i, address=t.data_ptr()):
            seen.append(index)
            return address
        t.data_ptr = pointer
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
        assert str(exc) == "invalid weight pointer" and seen[6:] == [0, 1]
    else:
        raise AssertionError("lost data_ptr exception")
    return dict(hits=hits, mutation=events, pointer_order=seen[:6], pointer_exception="ValueError",
                rejected=["empty_cache", "dtype", "bool", "raw_beta"])


def compare(work, path, native, io, replay, cases):
    subprocess.run(["git", "apply", GRID], cwd=work / "vllm", check=True)
    guards = []

    def guard(plan, *args):
        guards.append((plan.__code__, check(native, plan, *args)))

    with tempfile.TemporaryDirectory() as tmp:
        paths, route, _ = routed_paths(Path(tmp), replay)
        stub = Target(io.unpack, paths["route"])
        setup = (work, path, native, stub, cases, True)
        with prepared(*setup, policy_file="prefix.py") as base:
            original = HotQuery(io)
            with prepared(*setup, guard=guard, guard_api=(API, API)) as candidate:
                (code, checks), = guards
                base.info["diagnostic"] = diagnostic(original, base, cases)
                candidate.info["diagnostic"] = diagnostic(HotQuery(io, code), candidate, cases)
                result = paired(stub, io, cases, base, candidate, "capability")
                result.update(guards=checks, route=route, grid_sha256=sha(GRID),
                              prefix_sha256=sha(HERE.parent / "triton-prefix.patch"),
                              patch_sha256=sha(HERE / "triton-capability.patch"),
                              specialize_sha256=sha(work / "triton/python/src/specialize.cc"))
                return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("validation requires assertions")
    work = Path(sys.argv[1]).resolve()
    fetch(work, "triton")
    build(work, capability=True)
    main(work, Path(sys.argv[2]), compare)
