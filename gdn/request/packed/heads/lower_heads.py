# SPDX-License-Identifier: Apache-2.0
"""Trace the grouped convolution views through the real 910B2 recurrent launch."""

import ast
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import subprocess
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

import source_heads
from source_heads import consumer

TARGET = GPUTarget("npu", "Ascend910B2", 0)
ASCEND = "5275f4bf77327d27259ec55a613039cce1b95772"
GDN = "vllm_ascend/attention/gdn.py"
GDN_SHA = "1eb17a21e46ed74c1dbbd54f5444b3a25131d79deb204b6cb4693e8a680c5caf"


def store_checker():
    spec = importlib.util.spec_from_file_location("_head_locations", source_heads.RECURRENT / "lower.py")
    helper = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"consumer": consumer}):
        spec.loader.exec_module(helper)
    return helper.locations


def split_views(root):
    path = root / "packed_original" / GDN
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/vllm-project/vllm-ascend/{ASCEND}/{GDN}"
        path.write_bytes(subprocess.check_output(["curl", "-fsSL", "--max-time", "45", "--retry", "3", url]))
    data = path.read_bytes()
    assert hashlib.sha256(data).hexdigest() == GDN_SHA
    split, = [n for n in ast.parse(data).body if getattr(n, "name", None) == "_split_head_first_conv_output"]
    scope = dict(torch=torch)
    exec(compile(ast.Module(body=[split], type_ignores=[]), str(path), "exec"), scope)
    owner = torch.empty(64 * 64 * 128 + 64, dtype=torch.bfloat16)
    views = scope[split.name](owner[32:-32].view(64, 64, 128), 16, 32)
    for t, first in zip(views, (0, 16, 32), strict=True):
        assert t.data_ptr() == owner.data_ptr() + 2 * (32 + first * 8192)
        assert t.stride()[1:] == (128, 8192, 1)
    return views


def capture(mod, views, optimized):
    qkv = views if optimized else tuple(x.contiguous() for x in views)
    g = torch.empty((1, 64, 32), dtype=torch.float32)
    beta = torch.empty_like(g, dtype=torch.bfloat16)
    h = torch.empty((4, *consumer.PAGE), dtype=torch.float32)[3:4]
    kernel = mod.fused_recurrent_gated_delta_rule_fwd_kernel.fn
    extra = {"grouped_final": True} if optimized else {}
    with patch.object(kernel, "run") as submit:
        out, state = mod.fused_recurrent_gated_delta_rule_fwd(
            *qkv, g, beta, consumer.SCALE, h, inplace_final_state=False, use_qk_l2norm_in_kernel=True, **extra)
    submit.assert_called_once()
    kw = dict(submit.call_args.kwargs)
    grid = kw.pop("grid")
    kw.pop("warmup", None)
    assert grid == (1, 4, 32) and kw["USE_INITIAL_STATE"] and kw.get("GROUPED_FINAL", False) == optimized
    assert not any(kw[k] for k in ("IS_VARLEN", "IS_CONTINUOUS_BATCHING", "IS_SPEC_DECODING",
                                   "IS_KDA", "IS_BETA_HEADWISE", "INPLACE_FINAL_STATE"))
    assert kw["USE_QK_L2NORM_IN_KERNEL"]
    assert [kw[k] for k in ("B", "T", "H", "HV", "K", "V", "BK", "BV")] == [1, 64, 16, 32, 128, 128, 128, 32]
    for arg, view, submitted in zip("qkv", views, qkv, strict=True):
        assert kw[arg].data_ptr() == submitted.data_ptr()
        assert (kw[arg].data_ptr() == view.data_ptr()) == optimized
    assert kw["h0"].data_ptr() == h.data_ptr() and kw["ht"].data_ptr() == state.data_ptr() != h.data_ptr()
    assert state.shape == (1 if optimized else 64, *consumer.PAGE) and state.dtype == torch.float32
    assert out.shape == (1, 64, 32, 128) and out.is_contiguous() and out.dtype == torch.bfloat16
    assert kw["o"].data_ptr() == out.data_ptr()
    copies = sum(t.nbytes for t, v in zip(qkv, views) if t.data_ptr() != v.data_ptr())
    assert copies == (0 if optimized else 1048576)
    info = dict(grid=grid, allocated_bytes=state.nbytes, readout_bytes=out.nbytes,
                recurrence_layout_copy_bytes=copies, strides={k: kw[k].stride() for k in "qkv"},
                storage_offsets={k: kw[k].storage_offset() for k in "qkv"})
    return kernel, kw, info


def pointer_steps(ttir):
    # Resolve the loop pointer of each BF16 vector access to its tt.addptr
    # increment. Ignore scalar beta and make no assumptions about SSA names.
    constants = dict(re.findall(r"(%[\w.]+)\s*=\s*arith\.constant\s+dense<(\d+)>", ttir))
    increments = {ptr: int(constants[delta]) for ptr, delta in
                  re.findall(r"tt\.addptr\s+(%[\w.]+),\s*(%[\w.]+)", ttir) if delta in constants}
    accesses = re.findall(r"tt\.(load|store)\s+(%[\w.]+)[^\n]*tensor<(\d+)x!tt\.ptr<bf16>>", ttir)
    return sorted((op, int(width), increments[ptr]) for op, ptr, width in accesses)


def lower(out, label, mod, views, locations):
    optimized = label == "candidate"
    kernel, args, info = capture(mod, views, optimized)
    backend = AscendBackend(TARGET)
    bind = create_function_from_signature(kernel.signature, kernel.params, backend)
    bound, specs, opts = bind(**args)
    options, sig, constants, attrs = kernel._pack_args(backend, args, bound, specs, opts)
    assert sig["T"] == "i64" and all(sig[k] == "*bf16" for k in ("q", "k", "v", "o", "beta"))
    assert all(sig[k] == "*fp32" for k in ("g", "h0", "ht"))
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
    with patch("triton.backends.ascend.utils.get_cann_version", return_value=(9, 2, 1)):
        after = stages["ttadapter"](module, meta)
    (out / (label + ".mlir")).write_text(after)
    assert TARGET.arch in after and "tt.store" not in after
    writes = locations(before, "tt.store ")
    materialized = locations(after, "bufferization.materialize_in_destination")
    for stage in (writes, materialized):
        assert [(s["kind"], s["inside_loop"]) for s in stage] == [("output", True), ("state", not optimized)], stage
    steps = pointer_steps(before)
    expected = [("load", t.shape[-1] if i < 2 else 32, t.stride(1)) for i, t in enumerate((args["q"], args["k"], args["v"]))]
    assert steps == sorted(expected + [("store", 32, 4096)]), steps
    info.update(signature=sig, ttir_stores=writes, adapter_stores=materialized, vector_steps=steps,
                ttir_sha256=hashlib.sha256(before.encode()).hexdigest(),
                adapter_sha256=hashlib.sha256(after.encode()).hexdigest())
    print(label, info, flush=True)
    return info


if __name__ == "__main__":
    version = importlib.metadata.version("triton-ascend")
    assert __debug__ and version == "3.6.0.post3"
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        views, locations = split_views(root), store_checker()
        mods = {"original": consumer.module(root, False), "candidate": source_heads.module(root)}
        records = {label: lower(out, label, mod, views, locations) for label, mod in mods.items()}
    report = dict(arch=platform.machine(), vllm=consumer.REV, ascend=ASCEND, backend=version, target=TARGET.arch,
                  upstream_sha256=consumer.ORIGINAL, candidate_sha256=source_heads.CANDIDATE,
                  assumed_cann_version="9.2.1", last_stage="ttadapter", variants=records, device_compile=False)
    (out / "lower.json").write_text(json.dumps(report, indent=2) + "\n")
