# SPDX-License-Identifier: Apache-2.0
"""Lower both observed padded descriptor specializations on the Ascend backend."""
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
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from source_graph import stage, cpu_launch
import torch
from triton._C.libtriton import ir
from triton.backends.ascend.compiler import AscendBackend
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import ASTSource
from triton.runtime.jit import create_function_from_signature


def main(out, root):
    assert __debug__ and importlib.metadata.version("triton-ascend") == "3.6.0.post3"
    ops, _ = stage(root, full=False)
    events = json.loads((out / "padding.json").read_text())["launches"]
    assert [e["kwargs"] for e in events] == [dict(ROWS=r, PAD=0) for r in (4, 2)]
    variants = {f"rows{e['kwargs']['ROWS']}": lower(ops, e, out) for e in events}
    assert variants["rows4"]["signature"] == variants["rows2"]["signature"]
    assert variants["rows4"]["ttir_sha256"] != variants["rows2"]["ttir_sha256"]
    report = dict(arch=platform.machine(), target="Ascend910B2", backend="3.6.0.post3",
                  assumed_cann_version="9.2.1", device_compile=False, variants=variants)
    (out / "lower.json").write_text(json.dumps(report, indent=2) + "\n")


def lower(ops, event, out):
    rows = event["kwargs"]["ROWS"]
    launch = cpu_launch(ops)
    fn = ops._single_gdn_graph_inputs
    target = GPUTarget("npu", "Ascend910B2", 0)
    backend = AscendBackend(target)
    bind = create_function_from_signature(fn.signature, fn.params, backend)
    args = [torch.empty(shape, dtype=torch.int32) for shape, dtype in event["tensors"]]
    assert [x.numel() for x in args] == [1, 2, 4, 5, 5]
    with patch.object(fn, "run") as run:
        assert launch(*args, rows, 0)
    run.assert_called_once()
    args, kw = run.call_args.args, dict(run.call_args.kwargs)
    grid = kw.pop("grid")
    kw.pop("warmup", None)
    shapes = [[list(t.shape), str(t.dtype)] for t in args]
    assert event == dict(grid=list(grid), kwargs=kw, tensors=shapes)
    bound, specs, opts = bind(*args, **kw)
    options, sig, constants, attrs = fn._pack_args(backend, kw, bound, specs, opts)
    assert list(sig.values()).count("*i32") == 5
    src = ASTSource(fn,sig,constexprs=constants,attrs=attrs)
    ctx = ir.context()
    ir.load_dialects(ctx)
    backend.load_dialects(ctx)
    stages = {}
    backend.add_stages(stages,options,src.language)
    mod = src.make_ir(target,options,backend.get_codegen_implementation(options),backend.get_module_map(),ctx)
    meta = dict(target=target,**vars(options))
    mod = stages["ttir"](mod,meta)
    ttir = str(mod)
    counts = Counter()
    def count(op):
        counts[op.get_name()] += 1
    mod.walk(count)
    assert counts["tt.store"] == 3 and counts["tt.load"] == 3, counts
    assert not (counts["tt.gather"] or counts["tt.reduce"])
    with patch("triton.backends.ascend.utils.get_cann_version",return_value=(9,2,1)):
        adapter = stages["ttadapter"](mod,meta)
    assert target.arch in adapter and "tt.store" not in adapter
    (out / f"rows{rows}.ttir").write_text(ttir)
    (out / f"rows{rows}.mlir").write_text(adapter)
    candidate = dict(signature=sig, grid=list(grid), tensors=shapes, ttir=counts,
                     rows=kw['ROWS'],
                     ttir_sha256=hashlib.sha256(ttir.encode()).hexdigest(),
                     adapter_sha256=hashlib.sha256(adapter.encode()).hexdigest())
    return candidate


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(sys.argv[1]), Path(tmp))
