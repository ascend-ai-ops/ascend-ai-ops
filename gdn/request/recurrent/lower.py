"""Inspect state and output store regions after real Ascend lowering."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import sys
from unittest.mock import patch

os.environ["TRITON_INTERPRET"] = "0"
import consumer
import torch
from triton._C.libtriton import ir
from triton.backends.ascend.compiler import AscendBackend
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import ASTSource
from triton.runtime.jit import create_function_from_signature


def capture(mod, optimized):
    q, k, v = consumer._projections(0, 64)
    g = torch.empty((1, 64, 32), dtype=torch.float32)
    h = torch.empty((1, *consumer.PAGE), dtype=torch.float32)
    fn = mod.fused_recurrent_gated_delta_rule_fwd_kernel.fn
    extra = {"final_only": True} if optimized else {}
    with patch.object(fn, "run") as submit:
        _, out = mod.fused_recurrent_gated_delta_rule_fwd(
            q[None], k[None], v[None], g, g.bfloat16(), consumer.SCALE, h,
            inplace_final_state=False, use_qk_l2norm_in_kernel=True, **extra)
    submit.assert_called_once()
    kw = dict(submit.call_args.kwargs)
    grid = kw.pop("grid")
    kw.pop("warmup", None)
    assert tuple(grid) == (1, 4, 32)
    assert kw["USE_INITIAL_STATE"] and not kw["IS_CONTINUOUS_BATCHING"]
    assert kw["ht"].data_ptr() == out.data_ptr() and out.size(0) == (1 if optimized else 64)
    assert kw.get("FINAL_ONLY", False) == optimized
    return fn, kw, out.nbytes


def locations(text, op):
    # This kernel has one time loop and stores with distinct element widths.
    regions, stores = [], []
    for line in text.splitlines():
        clean = line.lstrip()
        depth = len(line) - len(clean)
        while regions and regions[-1] >= depth:
            regions.pop()
        if re.search(r"\bscf\.for\b", clean):
            regions.append(depth)
        if op in clean:
            if "bf16" in clean:
                kind = "output"
            elif "f32" in clean:
                kind = "state"
            else:
                kind = "other"
            stores.append(dict(kind=kind, inside_loop=bool(regions), operation=clean))
    return stores


def lower(root, folder, optimized):
    mod = consumer.module(root, optimized)
    fn, args, bytes_ = capture(mod, optimized)
    name = "final" if optimized else "all"
    target = GPUTarget("npu", "Ascend910B2", 0)
    backend = AscendBackend(target)
    bind = create_function_from_signature(fn.signature, fn.params, backend)
    bound, specs, opts = bind(**args)
    options, sig, constants, attrs = fn._pack_args(backend, args, bound, specs, opts)
    source = ASTSource(fn, sig, constexprs=constants, attrs=attrs)
    ctx = ir.context()
    ir.load_dialects(ctx)
    backend.load_dialects(ctx)
    stages = {}
    backend.add_stages(stages, options, source.language)
    module = source.make_ir(target, options, backend.get_codegen_implementation(options),
                            backend.get_module_map(), ctx)
    meta = dict(target=target, **vars(options))
    tt = stages["ttir"](module, meta)
    text = str(tt)
    (folder / (name + ".ttir")).write_text(text)
    stores = locations(text, "tt.store ")
    print(name, "ttir", stores, flush=True)
    with patch("triton.backends.ascend.utils.get_cann_version", return_value=(9, 2, 1)):
        adapter = stages["ttadapter"](tt, meta)
    (folder / (name + ".mlir")).write_text(adapter)
    after = locations(adapter, "bufferization.materialize_in_destination")
    print(name, "ttadapter", after, flush=True)
    assert target.arch in adapter and "tt.store" not in adapter
    expected = [("output", True), ("state", not optimized)]
    for stage in (stores, after):
        assert [(s["kind"], s["inside_loop"]) for s in stage] == expected, stage
    return dict(allocated_bytes=bytes_, grid=[1, 4, 32], ttir_stores=stores, adapter_stores=after,
                ttir_sha256=hashlib.sha256(text.encode()).hexdigest(),
                adapter_sha256=hashlib.sha256(adapter.encode()).hexdigest())


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    version = importlib.metadata.version("triton-ascend")
    assert __debug__ and version == "3.6.0.post3"
    results = {label: lower(Path.cwd() / "lower-source", folder, opt)
               for label, opt in (("all", False), ("final", True))}
    report = dict(arch=platform.machine(), vllm=consumer.REV, backend=version,
                  target="Ascend910B2", assumed_cann_version="9.2.1", last_stage="ttadapter",
                  variants=results, device_compile=False)
    (folder / "lower.json").write_text(json.dumps(report, indent=2) + "\n")
