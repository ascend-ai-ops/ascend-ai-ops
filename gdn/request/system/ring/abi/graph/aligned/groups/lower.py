"""Inspect the scalar three-group producer in the 910B2 backend with JIT enabled."""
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
from types import SimpleNamespace as NS
from group_source import base, stage
import torch
from triton._C.libtriton import ir
from triton.backends.ascend.compiler import AscendBackend
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import ASTSource
from triton.runtime.jit import create_function_from_signature


def main(out, root):
    assert __debug__ and importlib.metadata.version("triton-ascend") == "3.6.0.post3"
    ops, _ = stage(root, full=False)
    launch = base.cpu_launch(ops, True)
    fn = ops._aligned_three_gdn_graph
    target = GPUTarget("npu", "Ascend910B2", 0)
    backend = AscendBackend(target)
    bind = create_function_from_signature(fn.signature, fn.params, backend)
    events = json.loads((out / "groups.json").read_text())["launches"]
    ctx = NS(is_initialized=True, block_size=128, block_table_stride_req=256,
             aligned_index_block_table_ptrs=torch.empty(4, dtype=torch.int64)[1:],
             aligned_state_indices=torch.empty(3, 4, 1, dtype=torch.int32))
    b = NS(seq_lens=torch.empty(1, dtype=torch.int32), query_start_loc=torch.empty(2, dtype=torch.int32))
    dest = [torch.empty(n, dtype=torch.int32) for n in (4, 5, 5)]
    followers = tuple(torch.empty(4, dtype=torch.int32) for _ in range(2))
    with patch.object(fn, "run") as run:
        assert launch(ctx, b, *dest, followers) is not None
    run.assert_called_once()
    args, kw = run.call_args.args, dict(run.call_args.kwargs)
    grid = kw.pop("grid")
    kw.pop("warmup", None)
    shapes = [[list(t.shape), str(t.dtype)] for t in args]
    assert len(events) == 3 and kw == dict(MAX_REQS=4, BLOCK=128, multibuffer=False, unit_flag=False)
    assert all(e == dict(grid=list(grid), kwargs=kw, tensors=shapes) for e in events)
    bound, specs, opts = bind(*args, **kw)
    options, sig, constants, attrs = fn._pack_args(backend, kw, bound, specs, opts)
    assert list(sig.values()).count("*i32") == 8 and sig["table_ptrs"] == "*i64"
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
    assert counts["tt.store"] == 10 and counts["tt.load"] == 9, counts
    assert not (counts["tt.gather"] or counts["tt.reduce"])
    with patch("triton.backends.ascend.utils.get_cann_version",return_value=(9,2,1)):
        adapter = stages["ttadapter"](mod,meta)
    assert target.arch in adapter and "tt.store" not in adapter
    assert not any(op in adapter for op in ("linalg.fill", "tensor.insert_slice", "tensor.extract_slice"))
    (out/"candidate.ttir").write_text(ttir)
    (out/"candidate.mlir").write_text(adapter)
    candidate = dict(signature=sig, grid=list(grid), tensors=shapes, ttir=counts,
                     block=kw['BLOCK'], max_reqs=kw['MAX_REQS'],
                     ttir_sha256=hashlib.sha256(ttir.encode()).hexdigest(),
                     adapter_sha256=hashlib.sha256(adapter.encode()).hexdigest())
    report = dict(arch=platform.machine(), target=target.arch, backend="3.6.0.post3",
                  assumed_cann_version="9.2.1", device_compile=False, variants=dict(candidate=candidate))
    (out/"lower.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(sys.argv[1]), Path(tmp))
