# SPDX-License-Identifier: Apache-2.0
"""Lower the actual Ascend pre-copy signature for a single V2 request."""
from collections import Counter
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
from unittest.mock import patch

os.environ["TRITON_INTERPRET"] = "0"
import plugin
sys.path.insert(0, str(plugin.HERE.parents[2]))
from group_source import base
import torch
from triton._C.libtriton import ir
from triton.backends.ascend.compiler import AscendBackend
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import ASTSource
from triton.runtime.jit import create_function_from_signature


def lower(root, out, mode, source):
    fn, tiles, digest = plugin.stage(root, base.src, mode)
    if mode != "disabled":
        assert digest == source["target"]["kernel_sha256"]
    events = source["precopy"]
    assert tiles == 1 and len(events) == 2 and events[0] == events[1]
    event = events[0]
    assert event["grid"] == [1, 6, 1]
    args = [torch.empty(shape, dtype=getattr(torch, dtype.split(".")[-1])) for shape, dtype in event["tensors"]]
    assert len(args) == 13
    args.insert(4, 256)
    args.append(1)
    kw = dict(event["kwargs"])
    target = GPUTarget("npu", "Ascend910B2", 0)
    backend = AscendBackend(target)
    bind = create_function_from_signature(fn.signature, fn.params, backend)
    bound, specs, opts = bind(*args, **kw)
    options, sig, constants, attrs = fn._pack_args(backend, kw, bound, specs, opts)
    src = ASTSource(fn, sig, constexprs=constants, attrs=attrs)
    ctx = ir.context()
    ir.load_dialects(ctx)
    backend.load_dialects(ctx)
    stages = {}
    backend.add_stages(stages, options, src.language)
    mod = src.make_ir(target, options, backend.get_codegen_implementation(options), backend.get_module_map(), ctx)
    meta = dict(target=target, **vars(options))
    mod = stages["ttir"](mod, meta)
    ttir = str(mod)
    counts = Counter()

    def count(op):
        counts[op.get_name()] += 1

    mod.walk(count)
    (out / f"{mode}.ttir").write_text(ttir)
    large = [line for line in ttir.splitlines() if "8192x" in line and ("tt.load " in line or "tt.store " in line)]
    assert len(large) == (2 if mode == "wide" else 0), large
    with patch("triton.backends.ascend.utils.get_cann_version", return_value=(9, 2, 1)):
        adapter = stages["ttadapter"](mod, meta)
    (out / f"{mode}.mlir").write_text(adapter)
    assert target.arch in adapter and "tt.store" not in adapter
    assert ("8192xi32" in adapter) == (mode == "wide")
    return dict(signature=sig, source=digest, ttir=counts, wide_accesses=len(large),
                adapter_sha256=hashlib.sha256(adapter.encode()).hexdigest())


def main(root, out):
    assert __debug__ and importlib.metadata.version("triton-ascend") == "3.6.0.post3"
    reports = {}
    for mode in ("original", "disabled", "wide"):
        source = json.loads((out / ("original.json" if mode == "original" else "wide.json")).read_text())
        reports[mode] = lower(root / mode, out, mode, source)
    assert reports["original"]["ttir"] == reports["disabled"]["ttir"]
    assert reports["original"]["adapter_sha256"] == reports["disabled"]["adapter_sha256"]
    assert reports["original"]["signature"] == reports["wide"]["signature"]
    assert reports["wide"]["ttir"]["scf.for"] == reports["original"]["ttir"]["scf.for"] + 1
    report = dict(arch=platform.machine(), target="Ascend910B2", assumed_cann="9.2.1", variants=reports,
                  device_execution=False, device_compile=False)
    (out / "lower.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp), Path(sys.argv[1]))
