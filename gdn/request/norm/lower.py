"""Use the real launch ABI for two Ascend normalizers, without a device compiler."""
from collections import Counter
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
from unittest.mock import patch

os.environ["TRITON_INTERPRET"] = "0"
import torch
from triton._C.libtriton import ir
from triton.backends.ascend.compiler import AscendBackend
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import ASTSource
from triton.runtime.jit import create_function_from_signature

from project import packed_gate
from source import variants


@torch.no_grad()
def lower(out, label, obj, mod, n, candidate):
    kernel = mod._layer_norm_fwd_1pass_kernel_npu.fn.fn
    x = torch.zeros((n, 32, 128), dtype=torch.bfloat16)
    _, z = packed_gate(0, n)
    y = torch.empty_like(x)
    with patch.object(kernel, "run") as call:
        obj.forward_oot(x, z, out=y)
    call.assert_called_once()
    args, kw = call.call_args.args, dict(call.call_args.kwargs)
    grid = kw.pop("grid")
    kw.pop("warmup", None)
    assert grid == ((1, 1) if n == 1 else (32, 1))
    assert args[4].data_ptr() == z.data_ptr() and (args[6] is None) == candidate
    target = GPUTarget("npu", "Ascend910B2", 0)
    backend = AscendBackend(target)
    bind = create_function_from_signature(kernel.signature, kernel.params, backend)
    bound, specs, opts = bind(*args, **kw)
    options, sig, constants, attrs = kernel._pack_args(backend, kw, bound, specs, opts)
    assert bound["stride_z_token"] == z.stride(0)
    assert bound["BLOCK_M"] == (32 if candidate and n == 1 else 64)
    source = ASTSource(kernel, sig, constexprs=constants, attrs=attrs)
    ctx = ir.context()
    ir.load_dialects(ctx)
    backend.load_dialects(ctx)
    stages = {}
    backend.add_stages(stages, options, source.language)
    module = source.make_ir(target, options, backend.get_codegen_implementation(options),
                            backend.get_module_map(), ctx)
    meta = dict(target=target, **vars(options))
    mod = stages["ttir"](module, meta)
    before = str(mod)
    (out / (label + ".ttir")).write_text(before)
    counts = Counter()
    def count(op):
        name = op.get_name()
        counts[name] += 1
        if name in ("tt.load", "tt.store") and op.get_num_operands() > (1 if name == "tt.load" else 2):
            counts["masked"] += 1
    mod.walk(count)
    with patch("triton.backends.ascend.utils.get_cann_version", return_value=(9, 2, 1)):
        after = stages["ttadapter"](mod, meta)
    (out / (label + ".mlir")).write_text(after)
    materialized = [s.strip() for s in after.splitlines() if "bufferization.materialize_in_destination" in s]
    print(label, counts, materialized, flush=True)
    assert target.arch in after and "tt.store" not in after
    assert counts["tt.load"] == 3 and counts["tt.store"] == len(materialized) == (1 if candidate else 2)
    assert sum("bf16" in s for s in materialized) == 1
    assert "sqrt" in after and "linalg.reduce" in after
    if candidate and n == 1:
        assert counts["masked"] == 0
        assert all(op not in before + after for op in ("arith.remsi", "arith.remui", "arith.divsi", "arith.divui"))
    return dict(grid=grid, ttir=counts, writes=materialized, block=[bound["BLOCK_M"], bound["BLOCK_N"]],
                stride_z_token=bound["stride_z_token"], z_heads=bound["Z_HEADS"], signature=sig,
                ttir_sha256=hashlib.sha256(before.encode()).hexdigest(),
                adapter_sha256=hashlib.sha256(after.encode()).hexdigest())


if __name__ == "__main__":
    version = importlib.metadata.version("triton-ascend")
    assert __debug__ and version == "3.6.0.post3"
    out = Path(sys.argv[1])
    root = Path.cwd() / "norm-source"
    root.mkdir()
    records = {}
    for label, (obj, mod) in variants(root).items():
        for n in (1, 64):
            name = label + str(n)
            records[name] = lower(out, name, obj, mod, n, label == "candidate")
    report = dict(arch=platform.machine(), backend=version, target="Ascend910B2", last_stage="ttadapter",
                  assumed_cann_version="9.2.1", device_compile=False, variants=records)
    (out / "lower.json").write_text(json.dumps(report, indent=2) + "\n")
