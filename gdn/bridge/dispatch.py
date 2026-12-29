"""Compare direct eager run with the released grid closure on the same short-grid path."""
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch
import triton

from join import FILE, HERE, STREAMS, Target, main, prepared
from frontend import Frontend
from lookup import paired, window
from replay import digest


PATCH = HERE / "vllm-dispatch.patch"
GRID = HERE / "vllm-gridprep.patch"


def pre_hook(run, case):
    seen = []

    def hook(*args, **kwargs):
        seen.append((args, kwargs))

    run.kernel.add_pre_run_hook(hook)
    try:
        outputs = run.invoke(case, STREAMS[2])
    finally:
        run.kernel.pre_run_hooks.remove(hook)
    (args, options), = seen
    assert len(args) == 11 and all(a is b for a, b in zip(args, (*outputs, *case)))
    assert args[6:] == (1, 32, 17, 1.0, 20.0)
    assert "grid" not in options and "warmup" not in options
    return list(options.items())


def routes(run, case):
    # Stop at run for the raw-beta, general-grid and simulated capture cases.
    # Observe its caller without wrapping __getitem__ on the normal path.
    fn, wrapper = run.kernel, run.wrapper
    original = type(fn).__getitem__
    replaced = []
    calls = []

    def alternate(kernel, grid):
        replaced.append(grid)
        return original(kernel, grid)

    def record(*args, grid, warmup, **options):
        direct = sys._getframe(1).f_code is wrapper.__code__
        assert warmup is False and options["OUTPUT_RAW_BETA"] is True
        calls.append(dict(direct=direct, grid=grid, short=options["SHORT_32"]))

    w, a, b, d = case
    with patch.object(fn, "run", record):
        wrapper(*case, output_raw_beta=True)
        wrapper(w, a.new_empty((65, 32)), b.new_empty((65, 32)), d, output_raw_beta=True)
        with patch.object(torch.npu, "is_current_stream_capturing", return_value=True):
            wrapper(*case, output_raw_beta=True)
        with patch.object(torch, "npu", SimpleNamespace()):
            wrapper(*case, output_raw_beta=True)
        with patch.object(torch.compiler, "is_compiling", return_value=True):
            wrapper(*case, output_raw_beta=True)
        with patch.object(type(fn), "__getitem__", alternate):
            wrapper(*case, output_raw_beta=True)
    assert replaced == [(3, 1)]
    assert [c["direct"] for c in calls] == [True, False, False, False, False, False]
    assert [c["grid"] for c in calls] == [(3, 1), (48, 1)] + [(3, 1)] * 4
    names = ("eager", "general", "capturing", "unknown_capture", "compiling", "custom_getitem")
    return dict(zip(names, calls, strict=True))


def diagnostic(io, run, cases):
    probe = Frontend(io)
    probe.add("grid", run.wrapper, "grid = (")
    probe.add("run", run.kernel.run)
    ns = []

    def invoke(args, stream):
        outputs = run.invoke(args, stream)
        start, end = probe.clock.read()
        assert end > start
        ns.append(end - start)
        return outputs

    initial = torch.full((32, 128, 128), 1. / 128, dtype=torch.float64)
    with probe.probe():
        run.invoke(cases[0], STREAMS[0])
        _, outputs = window(invoke, cases, initial, 2)
    assert sys.monitoring.get_tool(sys.monitoring.PROFILER_ID) is None
    assert [digest(*out) for out in outputs] == [x["result_sha256"] for x in run.info["checks"]]
    return dict(sites=probe.sites, dispatch_ns=ns)


def compare(work, path, native, io, replay, cases):
    subprocess.run(["git", "apply", GRID], cwd=work / "vllm", check=True)
    root = work / "dispatch"
    target = root / FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, target)
    subprocess.run(["git", "apply", PATCH], cwd=root, check=True)
    stub = Target(io.unpack, replay)
    with (prepared(work, path, native, stub, cases, True, count_dispatch=True) as base,
          prepared(work, target, native, stub, cases, True, count_dispatch=True) as candidate):
        for run, closures in ((base, 4), (candidate, 0)):
            assert run.info["profile"]["__getitem__"] == closures and run.info["profile"]["run"] == 4
        options = pre_hook(base, cases[2])
        assert options == pre_hook(candidate, cases[2])
        checks = routes(candidate, cases[2])
        for run in (base, candidate):
            run.info["diagnostic"] = diagnostic(io, run, cases)
        result = paired(stub, io, cases, base, candidate, "direct")
        result.update(patch_sha256=hashlib.sha256(PATCH.read_bytes()).hexdigest(),
                      grid_sha256=hashlib.sha256(GRID.read_bytes()).hexdigest(),
                      triton=triton.__version__, pre_hook_options=options, routes=checks)
        return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("validation requires assertions")
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]), compare)
