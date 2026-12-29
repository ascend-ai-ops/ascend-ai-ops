"""Compare eager short-grid arithmetic with the retained BF16 prefix path."""
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import MagicMock, patch

import torch
import triton

from join import FILE, HERE, STREAMS, Target, main, prepared
from frontend import Frontend
from lookup import paired, window
from replay import digest


PATCH = HERE / "vllm-gridprep.patch"


class CoreCount(int):
    """Non-exact int to exercise the original expression outside timing."""


def routes(base, candidate):
    # Stop at the launch boundary for shapes outside the CPU replay's ABI.
    records = []
    for rows, heads, cores in ((16, 32, 2), (17, 32, 2), (17, 32, 3), (65, 32, 48),
                               (0, 32, 48), (17, 16, 48), (17, 32, CoreCount(3))):
        a = torch.empty((rows, heads), dtype=torch.bfloat16)
        w = torch.empty(heads)
        plans, calls = [], []
        for wrapper in (base, candidate):
            kernel = MagicMock()
            with (patch.dict(wrapper.__globals__, fused_gdn_gating_kernel=kernel,
                             get_vectorcore_num=lambda: cores),
                  patch.object(triton, "cdiv", wraps=triton.cdiv) as cdiv):
                wrapper(w, a, a, w)
                calls.append(cdiv.call_count)
            kernel.__getitem__.assert_called_once()
            launch = kernel.__getitem__.return_value
            launch.assert_called_once()
            grid, = kernel.__getitem__.call_args.args
            plans.append(dict(grid=grid, scalars=launch.call_args.args[6:], options=launch.call_args.kwargs))
        assert plans[0] == plans[1]
        short = heads == 32 and 0 < rows <= min(64, 8 * cores)
        assert plans[0]["options"]["SHORT_32"] is short
        assert plans[0]["grid"] == ((rows + 7) // 8 if short else cores, 1)
        assert calls == ([1, 0 if type(cores) is int else 1] if short else [2, 2])
        records.append(dict(rows=rows, heads=heads, cores=cores, exact=type(cores) is int,
                            cdiv_calls=calls, **plans[0]))
    return records


def diagnostic(io, run, cases, anchor):
    probe = Frontend(io)
    probe.add("entry", run.wrapper)
    probe.add("select", run.wrapper, anchor)
    probe.add("end", run.wrapper, "output_shape =")
    samples = []

    def invoke(args, stream):
        outputs = run.invoke(args, stream)
        entry, select, end = probe.clock.read()
        assert entry < select < end
        samples.append([select - entry, end - select])
        return outputs

    initial = torch.full((32, 128, 128), 1. / 128, dtype=torch.float64)
    with probe.probe():
        run.invoke(cases[0], STREAMS[0])  # Disable unrelated line events.
        _, outputs = window(invoke, cases, initial, 2)
    assert sys.monitoring.get_tool(sys.monitoring.PROFILER_ID) is None
    assert [digest(*out) for out in outputs] == [x["result_sha256"] for x in run.info["checks"]]
    return dict(sites=probe.sites, columns=["shape_cores_ns", "select_ns"], samples=samples)


def compare(work, path, native, io, replay, cases):
    root = work / "gridprep"
    target = root / FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, target)
    subprocess.run(["git", "apply", PATCH], cwd=root, check=True)
    stub = Target(io.unpack, replay)
    with (prepared(work, path, native, stub, cases, True) as base,
          prepared(work, target, native, stub, cases, True) as candidate):
        checks = routes(base.wrapper, candidate.wrapper)
        base.info["diagnostic"] = diagnostic(io, base, cases, "short_32 =")
        candidate.info["diagnostic"] = diagnostic(io, candidate, cases, "if type(batch)")
        result = paired(stub, io, cases, base, candidate, "gridprep")
        result.update(patch_sha256=hashlib.sha256(PATCH.read_bytes()).hexdigest(), routes=checks)
        return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("validation requires assertions")
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]), compare)
