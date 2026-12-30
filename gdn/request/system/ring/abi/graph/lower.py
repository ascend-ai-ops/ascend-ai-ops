"""Inspect the same joined launch in the 910B2 backend with JIT enabled."""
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
    launch = cpu_launch(ops)
    fn = ops._single_gdn_graph_inputs
    target = GPUTarget("npu", "Ascend910B2", 0)
    backend = AscendBackend(target)
    bind = create_function_from_signature(fn.signature, fn.params, backend)
    events = json.loads((out / "graph.json").read_text())["launches"]
    args = [torch.empty(n, dtype=torch.int32) for n in (1, 2, 4, 5, 5)]
    with patch.object(fn, "run") as run:
        assert launch(*args, 1, 0)
    run.assert_called_once()
    args, kw = run.call_args.args, dict(run.call_args.kwargs)
    grid = kw.pop("grid")
    kw.pop("warmup", None)
    shapes = [[list(t.shape), str(t.dtype)] for t in args]
    assert len(events) == 17 and kw == {"ROWS": 1, "PAD": 0}
    assert all(e == dict(grid=list(grid), kwargs=kw, tensors=shapes) for e in events[:15])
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
    (out/"candidate.ttir").write_text(ttir)
    (out/"candidate.mlir").write_text(adapter)
    candidate = dict(signature=sig, grid=list(grid), tensors=shapes, ttir=counts,
                     rows=kw['ROWS'],
                     ttir_sha256=hashlib.sha256(ttir.encode()).hexdigest(),
                     adapter_sha256=hashlib.sha256(adapter.encode()).hexdigest())
    report = dict(arch=platform.machine(), target=target.arch, backend="3.6.0.post3",
                  assumed_cann_version="9.2.1", device_compile=False, variants=dict(candidate=candidate))
    (out/"lower.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(sys.argv[1]), Path(tmp))
