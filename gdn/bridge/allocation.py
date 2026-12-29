"""Paired BF16 calls differing only in the wrapper's output allocation."""
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import MagicMock, patch

import torch

from join import FILE, HERE, STREAMS, Target, main, prepared
from frontend import Frontend
from lookup import paired, window
from replay import digest


PATCH = HERE / "vllm-new-empty.patch"


def check_routes(wrapper, cases):
    # Only inspect allocation here. Unsupported inputs must never be launched
    # against the replay's fixed BF16 layout.
    w, a, b, d = cases[0]
    other = {
        "subclass": (torch.nn.Parameter(a, False), b),
        "strided_view": (a, b.T.contiguous().T),
        "dtype": (a, b.float()),
        "general_grid": (a.new_empty((65, 32)), b.new_empty((65, 32))),
    }
    calls = {}
    with (patch.dict(wrapper.__globals__, fused_gdn_gating_kernel=MagicMock()),
          patch.object(torch, "empty", wraps=torch.empty) as empty):
        inputs = {f"case_{i}": (x, y) for i, (_, x, y, _) in enumerate(cases)}
        for key, (x, y) in (inputs | other).items():
            empty.reset_mock()
            g, beta = wrapper(w, x, y, d)
            calls[key] = empty.call_count
            assert calls[key] == (2 if key in other else 0)
            assert g.shape == beta.shape == (1, len(x), 32)
            assert g.dtype == torch.float32 and beta.dtype == y.dtype
            assert g.device == x.device and beta.device == y.device
            assert g.is_contiguous() and beta.is_contiguous()
    return calls


def diagnostic(io, run, cases):
    probe = Frontend(io)
    probe.add("begin", run.wrapper, "output_shape =")
    probe.add("end", run.wrapper, "grid = (")
    ns = []

    def invoke(args, stream):
        outputs = run.invoke(args, stream)
        begin, end = probe.clock.read()
        assert end > begin
        ns.append(end - begin)
        return outputs

    initial = torch.full((32, 128, 128), 1. / 128, dtype=torch.float64)
    with probe.probe():
        run.invoke(cases[0], STREAMS[0])  # Disable unrelated line events.
        _, outputs = window(invoke, cases, initial, 2)
    assert sys.monitoring.get_tool(sys.monitoring.PROFILER_ID) is None
    assert [digest(*out) for out in outputs] == [x["result_sha256"] for x in run.info["checks"]]
    return dict(sites=probe.sites, allocation_ns=ns)


def compare(work, path, native, io, replay, cases):
    root = work / "allocation"
    target = root / FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, target)
    subprocess.run(["git", "apply", PATCH], cwd=root, check=True)
    stub = Target(io.unpack, replay)
    with (prepared(work, path, native, stub, cases, True) as base,
          prepared(work, target, native, stub, cases, True) as candidate):
        calls = check_routes(candidate.wrapper, cases)
        for run in (base, candidate):
            run.info["diagnostic"] = diagnostic(io, run, cases)
        result = paired(stub, io, cases, base, candidate, "new_empty")
        result.update(patch_sha256=hashlib.sha256(PATCH.read_bytes()).hexdigest(), torch_empty_calls=calls)
        return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("validation requires assertions")
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]), compare)
