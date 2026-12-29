"""Compare the release and unit-y grid checks in the same BF16 JIT path."""
import cProfile
from inspect import getclosurevars
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch

import torch
from triton.backends.ascend import block_batching

from join import HERE, STREAMS, Target, load, main, prepared
from build import SOURCES
from frontend import Frontend
from jitpath import GRID, sha
from lookup import paired, window
from replay import digest


PATCH = HERE / "triton-smallgrid.patch"
SOURCE = Path("third_party/ascend/backend/block_batching.py")


def routes(original, candidate):
    # Stop at the two continuations for grids outside the replay's fixed ABI.
    class Extent(int):
        pass

    args = (object(),)

    def endpoint(name):
        def capture(values, options, shape, warmup, device, stream):
            assert values is args and shape is grid and (warmup, device, stream) == (False, 3, 17)
            return name, list(options.items())
        return capture

    tail, fallback = endpoint("ordinary"), endpoint("fallback")
    results = {}
    for label, grid, options in (
            ("limit", (8, 1), {}), ("over", (9, 1), {}), ("zero", (0, 1), {}),
            ("negative", (-1, 1), {}), ("bool", (8, True), {}), ("subclass", (Extent(8), 1), {}),
            ("product", (8, 2), {}), ("list", [8, 1], {}),
            ("auto", (8, 1), dict(block_batching_factor="auto", block_auto_contract=True)),
            ("explicit", (9, 1), dict(block_batching_factor=1)),
            ("batch", (8, 1), dict(block_batching_factor=2))):
        calls = [factory(tail, fallback, 8)(args, dict(keep=7, **options), grid, False, 3, 17)
                 for factory in (original, candidate)]
        assert calls[0] == calls[1]
        results[label] = calls[0]
    return results


def diagnostic(io, run, cases, factory, optimized):
    small = run.backend.jit_run
    bound = getclosurevars(small).nonlocals
    assert small.__code__ is factory(bound["jit_tail"], bound["fallback"], 48).__code__
    assert bound["vector_cores"] == 48
    # Confirm that the actual BF16 calls skip the generic extent generator.
    # Count only this code object, and stop profiling before timing.
    gen, = (c for c in small.__code__.co_consts if getattr(c, "co_name", None) == "<genexpr>")
    profile = cProfile.Profile()
    profile.enable()
    for args, stream in zip(cases, STREAMS):
        run.invoke(args, stream)
    profile.disable()
    calls = sum(e.callcount for e in profile.getstats() if e.code is gen)
    assert (calls == 0) == optimized

    probe = Frontend(io)
    probe.add("small_grid", small)
    probe.add("ordinary", bound["jit_tail"])
    samples = []

    def invoke(args, stream):
        outputs = run.invoke(args, stream)
        start, end = probe.clock.read()
        assert start < end
        samples.append(end - start)
        return outputs

    initial = torch.full((32, 128, 128), 1. / 128, dtype=torch.float64)
    with probe.probe():
        _, outputs = window(invoke, cases, initial, 2)
    assert sys.monitoring.get_tool(sys.monitoring.PROFILER_ID) is None
    assert [digest(*out) for out in outputs] == [x["result_sha256"] for x in run.info["checks"]]
    return dict(sites=probe.sites, small_grid_ns=samples, generator_calls=calls,
                source_sha256=sha(Path(small.__code__.co_filename)))


def reset(run):
    previous = run.backend.jit_run
    run.kernel.device_caches[0][1].clear()
    initial = run.backend.jit_run
    assert initial is not previous and initial.__code__ is previous.__code__
    limit = getclosurevars(initial).nonlocals["vector_cores"]
    assert limit == 1
    return limit


def compare(work, path, native, io, replay, cases):
    subprocess.run(["git", "apply", GRID], cwd=work / "vllm", check=True)
    root = work / "smallgrid"
    source = root / SOURCE
    source.parent.mkdir(parents=True)
    shutil.copyfile(work / "triton" / SOURCE.with_name("baseline.py"), source)
    assert sha(source) == sha(Path(block_batching.__file__)) == SOURCES["triton"]["sha256"][str(SOURCE)]
    subprocess.run(["git", "apply", PATCH], cwd=root, check=True)
    original = block_batching._bind_small_grid_launch
    optimized = load("triton.backends.ascend.gdn_smallgrid", source)._bind_small_grid_launch
    checks = routes(original, optimized)
    stub = Target(io.unpack, replay)
    setup = (work, path, native, stub, cases, True)
    # The release handler binds each launch once, including its own reset
    # continuation. Both paths still use the unmodified warm prefix plan.
    with (prepared(*setup) as base,
          patch.object(block_batching, "_bind_small_grid_launch", optimized),
          prepared(*setup) as candidate):
        base.info["diagnostic"] = diagnostic(io, base, cases, original, False)
        candidate.info["diagnostic"] = diagnostic(io, candidate, cases, optimized, True)
        result = paired(stub, io, cases, base, candidate, "smallgrid")
        result.update(routes=checks, reset_limits=[reset(base), reset(candidate)],
                      patch_sha256=sha(PATCH), grid_sha256=sha(GRID),
                      prefix_sha256=sha(HERE.parent / "triton-prefix.patch"))
        return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("validation requires assertions")
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]), compare)
