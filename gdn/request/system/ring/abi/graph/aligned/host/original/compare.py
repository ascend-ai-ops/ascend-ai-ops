# SPDX-License-Identifier: Apache-2.0
"""Compare the pinned V2 builder with joined dispatch, including CPU PyTorch writes."""
import ast
from contextlib import ExitStack
import gc
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
from statistics import median
import sys
import tempfile
from types import SimpleNamespace as NS
from unittest.mock import patch

HOST = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOST))
import measure as host
from measure import fixture, torch, triton


def upstream(case, root):
    # The parent loads the standalone patch with its flag disabled. Restore the
    # sole changed production method from the pristine source, before any call.
    base = fixture.base
    with patch.dict(base.src.PIN, base.PIN["original"]):
        raw = base.src._fetch(base.BUILDER)
    digest = sha256(raw).hexdigest()
    assert digest == base.PIN["original"][base.BUILDER]
    original = ast.parse(raw)
    staged = ast.parse((root / base.BUILDER).read_bytes())
    name = "AscendGDNAttentionMetadataBuilder"
    select = fixture.dispatch._select
    old, = select(original, name)
    new, = select(staged, name)
    build, = select(old, "build")
    changed, = select(new, "build")
    new.body[new.body.index(changed)] = build

    def definitions(tree):
        return [ast.dump(n) for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]

    assert definitions(staged) == definitions(original)
    namespace = vars(case.backend)
    cls = namespace[name]
    assert "_SINGLE_GDN_GRAPH_INPUTS" in cls.build.__code__.co_names
    assert not cls.build.__code__.co_freevars
    fixture.req.extract(base.BUILDER, [build], namespace)
    cls.build = namespace.pop("build")
    del namespace["_SINGLE_GDN_GRAPH_INPUTS"], namespace["prepare_single_gdn_graph_inputs"]
    assert "_SINGLE_GDN_GRAPH_INPUTS" not in cls.build.__code__.co_names
    assert "single_lengths" not in cls.build.__code__.co_varnames
    assert "_pad_decode_metadata" in cls.build.__code__.co_names
    assert isinstance(case.obj.owner, cls) and case.obj.owner._USE_COMMON_KERNEL_METADATA
    return digest


def paired(cases, n=256):
    runs = []
    order = ("original", "joined")
    gc.collect()
    gc.disable()
    try:
        for i in range(8):
            runs.append({k: host.window(cases[k], n) for k in (order if i % 2 == 0 else order[::-1])})
    finally:
        gc.enable()
    result = {}
    for metric in ("cpu_ns", "wall_ns"):
        before = [w["original"][metric] for w in runs]
        after = [w["joined"][metric] for w in runs]
        saved = [a - b for a, b in zip(before, after, strict=True)]
        correction = -median(saved)
        result[metric] = dict(original=median(before), joined=median(after), saved=median(saved),
                              fraction=median(d / a for d, a in zip(saved, before, strict=True)),
                              wins=sum(d > 0 for d in saved), break_even_correction=correction,
                              required_recovery=max(0, correction))
    return dict(calls_per_window=n, runs=runs, paired=result)


@torch.inference_mode()
def main(work, out):
    arch = platform.machine()
    prior = HOST / "evidence" / arch / "host.json"
    ref = json.loads(prior.read_text())
    assert __debug__ and arch == ref["arch"] and torch.__version__ == ref["torch"]
    assert version("triton-ascend") == ref["backend"] == "3.6.0.post3" and os.environ["TRITON_INTERPRET"] == "0"
    assert ref["mode"] == "FULL" and ref["batch_pins"] == fixture.BATCH_PINS
    aligned = fixture.ALIGNED / "evidence" / arch / "aligned.json"
    assert sha256(aligned.read_bytes()).hexdigest() == ref["source_sha256"]
    assert json.loads(aligned.read_text())["patch"] == sha256((fixture.ALIGNED / "aligned.patch").read_bytes()).hexdigest()
    torch.set_num_threads(1)
    target = host.GPUTarget("npu", ref["target"], 0)
    driver = NS(active=NS(get_current_device=lambda: 0, get_current_stream=lambda device: 0,
                          get_current_target=lambda: target))
    with ExitStack() as stack:
        stack.enter_context(patch.object(host.jit, "driver", driver))
        stack.enter_context(patch.object(torch, "npu", NS(is_current_stream_capturing=lambda: False), create=True))
        stack.enter_context(patch.object(triton.compiler, "CompiledKernel", host.Target))
        cases = fixture.routes(work)
        del cases["split"]  # Never install, invoke, profile or time this route.
        digest = upstream(cases["original"], work / "original")
        assert cases["original"].data is cases["joined"].data
        data = cases["original"].data
        assert data.prior == ref["graph_sha256"] and data.record == ref["input"]
        checks, profiles = {}, {}
        for name, case in cases.items():
            case.targets = {tag: host.install(fn, case, tag, stack) for tag, fn in case.kernels.items()}
            # Populate both aligned rows outside the timers from the actual
            # outgoing JIT operands. The same immutable batch is used throughout.
            checks[name] = host.check(case)
            assert checks[name] == ref["checks"][name]
            host.window(case, 32)
            profiles[name] = host.profile(case)
            assert profiles[name]["launches"] == 1
        samples = paired(cases)
        for name, case in cases.items():
            assert host.check(case) == checks[name]
    record = dict(arch=arch, backend=ref["backend"], python=platform.python_version(), torch=torch.__version__,
                  target=target.arch, mode="FULL", device_runtime=False, device_compile=False, interpreter=False,
                  driver="stub", timed_target="empty", original_writes="synchronous CPU PyTorch", capture="assumed",
                  host_sha256=sha256(prior.read_bytes()).hexdigest(), upstream_builder_sha256=digest,
                  input=data.record, checks=checks, warmup_calls=32, profile_one_hot_call=profiles, **samples)
    (out / "original.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(arch=arch, paired=samples["paired"], profiles=profiles)), flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp), Path(sys.argv[1]))
