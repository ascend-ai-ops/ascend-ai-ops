# SPDX-License-Identifier: Apache-2.0
"""Lower the actual eager 64-token GDN preparation launches to Ascend adapter IR."""

from collections import Counter
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import sys
import tempfile
from unittest.mock import patch

os.environ["TRITON_INTERPRET"] = "0"
import torch
from triton._C.libtriton import ir
from triton.backends.ascend.compiler import AscendBackend
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import ASTSource
from triton.runtime.jit import create_function_from_signature

from source import FLA, REV, VLLM, variants

TARGET = GPUTarget("npu", "Ascend910B2", 0)


def capture(produce, candidate):
    qkvz = torch.empty((64, 12288), dtype=torch.bfloat16)
    ba = torch.empty((64, 64), dtype=torch.bfloat16)
    with patch.object(produce.kernel, "run") as submit:
        qkv, z, b, a, core = produce(qkvz, ba)
    submit.assert_called_once()
    args, kw = submit.call_args.args, dict(submit.call_args.kwargs)
    grid = kw.pop("grid")
    kw.pop("warmup", None)
    assert grid == ((32,) if candidate else (32, 1))
    assert z.stride() == (12288, 128, 1) and z.storage_offset() == 8192
    assert z.data_ptr() == qkvz.data_ptr() + 8192 * qkvz.element_size()
    assert (qkv.data_ptr() == qkvz.data_ptr()) == candidate
    assert qkv.stride() == ((12288, 1) if candidate else (8192, 1))
    expected = (b, a, core, ba) if candidate else (qkv, b, a, core, qkvz, ba)
    pointers = [t.data_ptr() for t in args if isinstance(t, torch.Tensor)]
    assert pointers == [t.data_ptr() for t in expected]
    assert len(set(pointers)) == len(expected)
    assert all(t.dtype == torch.bfloat16 and t.is_contiguous() for t in expected)
    outputs = (b, a, core) if candidate else (qkv, b, a, core)
    handoff = dict(grid=grid, programs=math.prod(grid), route=produce.last["route"],
                   qkv_stride=qkv.stride(), z_stride=z.stride(), qkv_is_view=candidate,
                   allocated_bytes=sum(x.nbytes for x in outputs),
                   qkv_copy_bytes=0 if candidate else qkv.nbytes)
    return args, kw, handoff


def lower(out, label, produce):
    candidate = label == "candidate"
    args, kw, info = capture(produce, candidate)
    kernel = produce.kernel
    backend = AscendBackend(TARGET)
    bind = create_function_from_signature(kernel.signature, kernel.params, backend)
    bound, specs, opts = bind(*args, **kw)
    options, sig, constants, attrs = kernel._pack_args(backend, kw, bound, specs, opts)
    buffers = [name for name, typ in sig.items() if typ == "*bf16"]
    if candidate:
        assert buffers == ["b", "a", "core", "mixed_ba"] and len(sig) == 4
    else:
        assert buffers == ["mixed_qkv_ptr", "b_ptr", "a_ptr", "core_attn_out_ptr", "mixed_qkvz_ptr", "mixed_ba_ptr"]
        assert bound["num_tokens"] == 64 and bound["QKVZ_ROW_STRIDE"] == 12288
        assert bound["BLOCK_ROWS"] == 2 and bound["BLOCK_COLS"] == bound["QKV_WIDTH"] == 8192
        assert bound["BLOCK_CORE"] == 4096 and bound["BLOCK_HEADS"] == 32

    src = ASTSource(kernel, sig, constexprs=constants, attrs=attrs)
    ctx = ir.context()
    ir.load_dialects(ctx)
    backend.load_dialects(ctx)
    stages = {}
    backend.add_stages(stages, options, src.language)
    module = src.make_ir(TARGET, options, backend.get_codegen_implementation(options), backend.get_module_map(), ctx)
    meta = dict(target=TARGET, **vars(options))
    module = stages["ttir"](module, meta)
    before = str(module)
    (out / (label + ".ttir")).write_text(before)
    counts = Counter()

    def count(op):
        name = op.get_name()
        counts[name] += 1
        if name in ("tt.load", "tt.store") and op.get_num_operands() > (1 if name == "tt.load" else 2):
            counts["masked"] += 1

    module.walk(count)
    with patch("triton.backends.ascend.utils.get_cann_version", return_value=(9, 2, 1)):
        after = stages["ttadapter"](module, meta)
    (out / (label + ".mlir")).write_text(after)
    writes = [line.strip() for line in after.splitlines() if "bufferization.materialize_in_destination" in line]
    kinds = Counter(re.findall(r"tt\.tensor_kind\s*=\s*(\d+)", after))
    print(label, info, counts, kinds, writes, flush=True)
    assert TARGET.arch in after and "tt.load" not in after and "tt.store" not in after
    assert counts["tt.load"] == (2 if candidate else 3)
    assert counts["tt.store"] == (3 if candidate else 4)
    assert kinds["0"] == (1 if candidate else 2) and kinds["1"] == counts["tt.store"]
    if candidate:
        assert counts["masked"] == 0
    info.update(signature=sig, ttir=counts, adapter_tensor_kinds=kinds, writes=writes,
                ttir_sha256=hashlib.sha256(before.encode()).hexdigest(),
                adapter_sha256=hashlib.sha256(after.encode()).hexdigest())
    return info


if __name__ == "__main__":
    version = importlib.metadata.version("triton-ascend")
    assert __debug__ and version == "3.6.0.post3"
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    # git apply must not inherit a prefix from the enclosing Actions checkout.
    with tempfile.TemporaryDirectory() as temp:
        producers = variants(Path(temp))
        records = {label: lower(folder, label, producer) for label, producer in producers.items()}
    assert records["original"]["allocated_bytes"] - records["candidate"]["allocated_bytes"] == 1048576
    report = dict(arch=platform.machine(), backend=version, target=TARGET.arch, last_stage="ttadapter",
                  ascend=REV, vllm=VLLM, required_fla_source=FLA, assumed_cann_version="9.2.1",
                  device_compile=False, convolution_executed=False, variants=records)
    (folder / "lower.json").write_text(json.dumps(report, indent=2) + "\n")
