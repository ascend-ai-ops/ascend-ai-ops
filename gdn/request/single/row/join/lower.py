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
from types import SimpleNamespace as NS
import joined
import torch
from triton._C.libtriton import ir
from triton.backends.ascend.compiler import AscendBackend
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import ASTSource
from triton.runtime.jit import create_function_from_signature


def main(out, root):
    assert __debug__ and importlib.metadata.version("triton-ascend") == "3.6.0.post3"
    t, op = joined.load(root, joined.src.load(root, False))
    obj = t.__new__(t)
    obj.num_kv_cache_groups, obj.cp_size = 2, 1
    obj.block_table_ptrs = torch.zeros(2, dtype=torch.uint64)
    obj.block_table_strides = torch.full((2,),16,dtype=torch.int64)
    obj.block_sizes_tensor = torch.tensor([16,128],dtype=torch.int32)
    obj.slot_mapping_enabled = torch.tensor([True,False])
    obj.slot_mappings = torch.empty(2,512,dtype=torch.int32)
    obj._slot_mapping_views = None
    obj.input_block_table_ptrs = torch.zeros(2, dtype=torch.uint64)
    obj.input_block_tables = [torch.zeros(4, 16, dtype=torch.int32) for _ in range(2)]
    obj.num_blocks = NS(gpu=torch.zeros(2, 4, dtype=torch.int32))
    obj.has_sliding_window_groups = False
    obj._num_dirty_rows = 1
    batch = NS(idx_mapping=torch.tensor([2]), idx_mapping_np=[2], positions=torch.tensor([79]),
               query_start_loc=torch.tensor([0, 1], dtype=torch.int32), num_reqs=1,
               num_reqs_after_padding=1, num_tokens=1, num_tokens_after_padding=1,
               has_prefill=False, num_draft_tokens=0)
    fn = op._gather_single_with_slots
    with patch.object(fn, "run") as launch:
        assert obj.try_prepare_single_attn(batch) is not None
    launch.assert_called_once()
    args, kw = launch.call_args.args, dict(launch.call_args.kwargs)
    assert kw.pop("grid") == (2,1) and kw["PAD_ID"] == -1
    kw.pop("warmup", None)
    signature = [[list(t.shape), str(t.dtype)] for t in args if isinstance(t, torch.Tensor)]
    evidence = json.loads((out/"joined.json").read_text())["variants"]["candidate"]["rotating"]["launches"]
    assert len(args) == 11 and args[7] == 4
    assert all(row["signature"] == signature for row in evidence)
    target = GPUTarget("npu","Ascend910B2",0)
    backend = AscendBackend(target)
    bind = create_function_from_signature(fn.signature,fn.params,backend)
    bound, specs, opts = bind(*args, **kw)
    options, sig, constants, attrs = fn._pack_args(backend,kw,bound,specs,opts)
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
    assert counts["tt.store"] >= 2 and "tensor<512xi32>" in ttir and "tensor<1024xi32>" in ttir
    assert not (counts["tt.gather"] or counts["tt.reduce"])
    with patch("triton.backends.ascend.utils.get_cann_version",return_value=(9,2,1)):
        adapter = stages["ttadapter"](mod,meta)
    assert target.arch in adapter and "tt.store" not in adapter
    (out/"candidate.ttir").write_text(ttir)
    (out/"candidate.mlir").write_text(adapter)
    candidate = dict(signature=sig, grid=[2,1], ttir=counts,
                     args=signature, count_pitch=args[7],
                     ttir_sha256=hashlib.sha256(ttir.encode()).hexdigest(),
                     adapter_sha256=hashlib.sha256(adapter.encode()).hexdigest())
    report = dict(arch=platform.machine(), target=target.arch, backend="3.6.0.post3",
                  assumed_cann_version="9.2.1", device_compile=False, variants=dict(candidate=candidate))
    (out/"lower.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(sys.argv[1]), Path(tmp))
