"""Compile the single decode input launch on the CPU up to the Ascend adapter."""
from collections import Counter
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch
import triton
import triton.language as tl
from triton._C.libtriton import ir
from triton.backends.ascend.compiler import AscendBackend
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import ASTSource
from triton.runtime.jit import create_function_from_signature

with patch.dict(sys.modules, {"vllm.triton_utils": SimpleNamespace(triton=triton, tl=tl)}):
    from single_decode import _prepare_single_decode as fn


def main(folder):
    assert __debug__ and importlib.metadata.version("triton-ascend") == "3.6.0.post3"
    target = GPUTarget("npu", "Ascend910B2", 0)
    backend = AscendBackend(target)
    expected = [((1,), torch.int64), ((4,), torch.int32), ((4,), torch.int32),
                ((4, 1), torch.int64), ((512,), torch.int64), ((4,), torch.int32),
                ((6,), torch.int32), ((512,), torch.int32), ((2,), torch.int32),
                ((1,), torch.int32), ((1,), torch.int64), ((512,), torch.bool)]
    args = [torch.empty(shape, dtype=dtype) for shape, dtype in expected]
    observed = folder / "signature.txt"
    if observed.exists():
        assert json.loads(observed.read_text()) == [[list(t.shape), str(t.dtype)] for t in args]
    bind = create_function_from_signature(fn.signature, fn.params, backend)
    bound, specs, opts = bind(*args)
    options, sig, constants, attrs = fn._pack_args(backend, {}, bound, specs, opts)
    src = ASTSource(fn, sig, constexprs=constants, attrs=attrs)
    ctx = ir.context()
    ir.load_dialects(ctx)
    backend.load_dialects(ctx)
    stages = {}
    backend.add_stages(stages, options, src.language)
    mod = src.make_ir(target, options, backend.get_codegen_implementation(options),
                      backend.get_module_map(), ctx)
    meta = dict(target=target, **vars(options))
    mod = stages["ttir"](mod, meta)
    ttir = str(mod)
    (folder / "single.ttir").write_text(ttir)
    counts = Counter()
    def visit(op):
        counts[op.get_name()] += 1
    mod.walk(visit)
    with patch("triton.backends.ascend.utils.get_cann_version", return_value=(9, 2, 1)):
        adapter = stages["ttadapter"](mod, meta)
    (folder / "single.mlir").write_text(adapter)
    assert target.arch in ttir and target.arch in adapter and "tt.store" not in adapter
    assert counts["tt.load"] == 4 and counts["tt.store"] == 17, counts
    assert not counts["scf.for"] and "scf.for" not in adapter
    assert len(sig) == 12 and sig["sampled"] == sig["idx_mapping"] == sig["positions"] == "*i64"
    assert sig["input_ids"] == sig["seq_lens"] == sig["query_offsets"] == "*i32"
    record = dict(arch=platform.machine(), target=target.arch, backend="3.6.0.post3", grid=[1],
                  assumed_cann_version="9.2.1", last_stage="ttadapter", signature=sig,
                  observed_signature=observed.exists(), ttir=counts, device_compile=False,
                  ttir_sha256=hashlib.sha256(ttir.encode()).hexdigest(),
                  adapter_sha256=hashlib.sha256(adapter.encode()).hexdigest())
    print(record, flush=True)
    (folder / "lower.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
