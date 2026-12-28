"""Lower the real vLLM kernel with Triton-Ascend. Stop before npubin/CANN."""
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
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

from inputs import inputs

HERE = Path(__file__).resolve().parent
FILE = "vllm_ascend/ops/triton/fused_gdn_gating.py"


def capture(path, raw):
    imports = {
        "vllm.triton_utils": SimpleNamespace(tl=tl, triton=triton),
        "vllm_ascend.ops.triton.triton_utils": SimpleNamespace(get_vectorcore_num=lambda: 48),
    }
    spec = importlib.util.spec_from_file_location("gating", path)
    mod = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, imports):
        spec.loader.exec_module(mod)
    fn = mod.fused_gdn_gating_kernel
    w, a, b, d = inputs(64, 32, phase=int(raw))
    with patch.object(mod, "fused_gdn_gating_kernel") as stub:
        mod.fused_gdn_gating_patch(torch.nn.Parameter(w, False), a.bfloat16(), b.bfloat16(),
                                   torch.nn.Parameter(d.bfloat16(), False), output_raw_beta=raw)
        grid, = stub.__getitem__.call_args.args
        call = stub.__getitem__.return_value.call_args
        return fn, grid, call.args, call.kwargs


def lower(path, raw, folder, name):
    fn, grid, args, kwargs = capture(path, raw)
    target = GPUTarget("npu", "Ascend910B2", 0)
    backend = AscendBackend(target)
    binder = create_function_from_signature(fn.signature, fn.params, backend)
    bound, specs, opts = binder(*args, **kwargs)
    # Use the release JIT to derive pointer types, non-specialized scalars,
    # layout attributes and compile-time tile sizes from the actual wrapper.
    options, signature, constants, attrs = fn._pack_args(backend, kwargs, bound, specs, opts)
    source = ASTSource(fn, signature, constexprs=constants, attrs=attrs)
    ctx = ir.context()
    ir.load_dialects(ctx)
    backend.load_dialects(ctx)
    stages = {}
    backend.add_stages(stages, options, source.language)
    module = source.make_ir(target, options, backend.get_codegen_implementation(options),
                            backend.get_module_map(), ctx)
    meta = dict(target=target, **vars(options))
    mod = stages["ttir"](module, meta)
    ttir = str(mod)
    (folder / (name + ".ttir")).write_text(ttir)
    assert "Ascend910B2" in ttir and "tt.store" in ttir
    rows, heads = kwargs["BLK_BATCHES"], kwargs["BLK_HEADS"]
    assert f"tensor<{rows}x{heads}x" in ttir
    # Only select the target toolchain's pass policy. No CANN or device
    # compiler is present on the hosted CPU runner.
    with patch("triton.backends.ascend.utils.get_cann_version", return_value=(9, 2, 1)):
        adapter = stages["ttadapter"](mod, meta)
    (folder / (name + ".mlir")).write_text(adapter)
    assert "func.func" in adapter and "tt.store" not in adapter
    counts = {op: len(re.findall(r"(?<![\w.])" + re.escape(op) + r"\b", adapter))
              for op in ("memref.copy", "linalg.transpose", "linalg.generic", "scf.for", "tensor.empty",
                         "math.exp", "math.log", "arith.truncf")}
    return dict(grid=grid, tile=[rows, heads], raw=raw, mode=options.compile_mode,
                signature=signature, ttir_sha256=hashlib.sha256(ttir.encode()).hexdigest(),
                adapter_sha256=hashlib.sha256(adapter.encode()).hexdigest(), static_sites=counts)


def main(root, output):
    original = (root / FILE).read_bytes()
    pinned = json.loads((HERE / "sources.json").read_text())["vllm"]
    assert __debug__ and hashlib.sha256(original).hexdigest() == pinned["sha256"][FILE]
    report = dict(arch=platform.machine(), target="Ascend910B2", repo=pinned["rev"],
                  backend=importlib.metadata.version("triton-ascend"), variants={},
                  assumed_cann_version="9.2.1", cann_installed=False, last_stage="ttadapter")
    with tempfile.TemporaryDirectory() as tmp:
        candidate = Path(tmp) / FILE
        candidate.parent.mkdir(parents=True)
        candidate.write_bytes(original)
        subprocess.run(["git", "apply", HERE / "ascend-grid.patch"], cwd=tmp, check=True)
        for raw in (False, True):
            for label, path in (("original", root / FILE), ("candidate", candidate)):
                name = label + ("-raw" if raw else "-sigmoid")
                report["variants"][name] = lower(path, raw, output.parent, name)
                print(name, report["variants"][name], flush=True)
            left, right = list(report["variants"].values())[-2:]
            assert left["signature"] == right["signature"]
            assert left["tile"] == [64, 8] and right["tile"] == [8, 32]
            assert left["grid"] == (48, 1) and right["grid"] == (8, 1)
    output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("validation requires assertions")
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]))
