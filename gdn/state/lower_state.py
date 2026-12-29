"""Capture the vLLM state wrappers and stop Triton-Ascend at ttadapter."""
from collections import Counter, defaultdict
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import re
import sys
from unittest.mock import patch

import torch
from triton._C.libtriton import ir
from triton.backends.ascend.compiler import AscendBackend
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import ASTSource
from triton.runtime.jit import create_function_from_signature

from state_source import SPEC, modules

SHAPE = (32, 128, 128)
WIDTH = math.prod(SHAPE)
TARGET = GPUTarget("npu", "Ascend910B2", 0)
CANN_POLICY = (9, 2, 1)


def capture(mod, cast):
    # Match consume.py, including the non-unit strides and offsets. The mocks
    # capture dispatch only. No tensor values are computed by these launches.
    cache = torch.empty((4, WIDTH + 13), dtype=torch.float32)[:, :WIDTH].view(4, *SHAPE)
    if cast:
        ids = torch.tensor([3, 2, 0, 1], dtype=torch.int64)[::2]
        flags = torch.tensor([True, False, False, True])[::2]
    else:
        ids = torch.tensor([9, 3, 9, 0], dtype=torch.int32)[1::2]
        flags = torch.tensor([False, True, False, False])[1::2]
    gather, scatter = mod._gather_ssm_states_kernel, mod._scatter_ssm_states_kernel
    with (patch.object(mod, "_gather_ssm_states_kernel") as read,
          patch.object(mod, "_scatter_ssm_states_kernel") as write):
        dense = mod.gather_ssm_states(cache, ids, flags, output_dtype=torch.bfloat16 if cast else None)
        if not cast:
            dense = torch.empty((2, WIDTH + 7), dtype=cache.dtype)[:, :WIDTH].view(2, *SHAPE)
        mod.scatter_ssm_states_(cache, ids, dense)
    for direction, fn, stub in (("gather", gather, read), ("scatter", scatter, write)):
        grid, = stub.__getitem__.call_args.args
        yield direction, fn, grid, stub.__getitem__.return_value.call_args


def inspect_ttir(module, signature):
    """Inspect MLIR regions and typed operands independently of printed SSA names."""
    entry = module.get_function(module.get_entry_func_name())
    args = [k for k, v in signature.items() if v != "constexpr"]
    stride = entry.args(args.index("stride_state_batch")).id()
    sites, regions, branches = Counter(), defaultdict(Counter), []

    def visit(op):
        name = op.get_name()
        sites[name] += 1
        if name == "arith.muli" and op.get_result(0).get_type().is_integer(64):
            if stride in (op.get_operand(0).id(), op.get_operand(1).id()):
                sites["state_stride_mul_i64"] += 1
        if name == "scf.if" and op.get_num_regions() == 2:
            branches.append([op.get_region(i).id() for i in (0, 1)])
        if name in ("tt.load", "tt.store"):
            region = op.get_block().get_parent().id()
            regions[region][name] += 1
            if name == "tt.load" and op.get_num_operands() > 1:
                sites["masked_loads"] += 1

    module.walk(visit)
    return dict(sites=sites, branches=[dict(hot=regions[a], cold=regions[b]) for a, b in branches])


def lower(folder, name, direction, fn, grid, call, block, cast):
    backend = AscendBackend(TARGET)
    bind = create_function_from_signature(fn.signature, fn.params, backend)
    bound, specs, opts = bind(*call.args, **call.kwargs)
    options, signature, constants, attrs = fn._pack_args(backend, call.kwargs, bound, specs, opts)
    gather = direction == "gather"
    peer = "output_ptr" if gather else "source_ptr"
    assert bound["row_size"] == WIDTH and bound["BLOCK_SIZE"] == block
    assert grid == (WIDTH // block, 2) and bound["stride_state_batch"] == WIDTH + 13
    assert bound["stride_indices"] == 2 and signature["stride_state_batch"] == "i64"
    assert signature["indices_ptr"] == ("*i64" if cast else "*i32")
    assert signature["state_ptr"] == "*fp32" and signature[peer] == ("*bf16" if cast else "*fp32")
    if gather:
        assert bound["stride_has_initial_state"] == 2 and bound["has_initial_state_ptr"].dtype == torch.bool
    else:
        assert signature["stride_source_batch"] == "i64"
        assert bound["stride_source_batch"] == (WIDTH if cast else WIDTH + 7)

    source = ASTSource(fn, signature, constexprs=constants, attrs=attrs)
    ctx = ir.context()
    ir.load_dialects(ctx)
    backend.load_dialects(ctx)
    stages = {}
    backend.add_stages(stages, options, source.language)
    module = source.make_ir(TARGET, options, backend.get_codegen_implementation(options),
                            backend.get_module_map(), ctx)
    meta = dict(target=TARGET, **vars(options))
    module = stages["ttir"](module, meta)
    ttir = str(module)
    (folder / (name + ".ttir")).write_text(ttir)
    stats = inspect_ttir(module, signature)
    sites = stats["sites"]
    assert sites["state_stride_mul_i64"] and sites["tt.load"] and sites["tt.store"], stats
    assert f"tensor<{block}x" in ttir and TARGET.arch in ttir
    if gather and block == 8192:
        # Only the flag load can be outside the hot branch. A cold program
        # writes its entire tile without dereferencing the indices or cache.
        assert any(b["cold"]["tt.store"] and not b["cold"]["tt.load"]
                   and b["hot"]["tt.load"] == sites["tt.load"] - 1 >= 2
                   for b in stats["branches"]), stats
    elif gather:
        assert sites["masked_loads"] >= 2, stats

    # Match gdn/lower.py. Select a pass policy without invoking the device compiler.
    with patch("triton.backends.ascend.utils.get_cann_version", return_value=CANN_POLICY):
        adapter = stages["ttadapter"](module, meta)
    (folder / (name + ".mlir")).write_text(adapter)
    assert "func.func" in adapter and "tt.load" not in adapter and "tt.store" not in adapter
    assert "f32" in adapter and (not cast or "bf16" in adapter)
    counts = {op: len(re.findall(r"(?<![\w.])" + re.escape(op) + r"\b", adapter))
              for op in ("scf.if", "arith.muli", "arith.extsi", "arith.truncf", "arith.extf",
                         "memref.load", "memref.copy", "linalg.fill", "bufferization.materialize_in_destination")}
    return dict(grid=grid, programs=math.prod(grid), block=bound["BLOCK_SIZE"], signature=signature,
                strides={k: v for k, v in bound.items() if k.startswith("stride_")},
                mode=options.compile_mode, ttir=stats, static_sites=counts,
                ttir_sha256=hashlib.sha256(ttir.encode()).hexdigest(),
                adapter_sha256=hashlib.sha256(adapter.encode()).hexdigest())


def main(root, folder):
    folder.mkdir(parents=True, exist_ok=True)
    report = dict(arch=platform.machine(), target=TARGET.arch, rev=SPEC["rev"], shape=SHAPE,
                  backend=importlib.metadata.version("triton-ascend"), variants={},
                  assumed_cann_version=".".join(map(str, CANN_POLICY)), last_stage="ttadapter")
    assert report["backend"] == "3.6.0.post3"
    for label, mod in modules(root).items():
        block = {"original": 1024, "candidate": 8192}[label]
        for cast in (False, True):
            for direction, fn, grid, call in capture(mod, cast):
                name = "-".join((label, "cast" if cast else "fp32", direction))
                item = lower(folder, name, direction, fn, grid, call, block, cast)
                report["variants"][name] = item
                print(name, item, flush=True)
    (folder / "lower.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]))
