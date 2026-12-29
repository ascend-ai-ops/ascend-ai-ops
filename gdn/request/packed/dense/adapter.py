# SPDX-License-Identifier: Apache-2.0
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import sys
import tempfile
from unittest.mock import patch

os.environ["TRITON_INTERPRET"] = "0"
from load_dense import HERE, producers, source
import torch
from triton._C.libtriton import ir
from triton.backends.ascend.compiler import AscendBackend
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import ASTSource
from triton.runtime.jit import create_function_from_signature


def lower(test, folder):
    qkvz = torch.empty((64, 12288), dtype=torch.bfloat16)
    ba = torch.empty((64, 64), dtype=torch.bfloat16)
    kernel = test.kernel
    with patch.object(kernel, "run") as submit:
        qkv, z, b, a, core = test(qkvz, ba)
    submit.assert_called_once()
    args, kw = submit.call_args.args, dict(submit.call_args.kwargs)
    assert kw.pop("grid") == (32,)
    kw.pop("warmup", None)
    assert [x.data_ptr() for x in args] == [x.data_ptr() for x in (qkv, b, a, qkvz, ba)]
    assert core.data_ptr() not in [x.data_ptr() for x in args]
    target = GPUTarget("npu", "Ascend910B2", 0)
    backend = AscendBackend(target)
    bind = create_function_from_signature(kernel.signature, kernel.params, backend)
    bound, specs, opts = bind(*args, **kw)
    options, sig, constants, attrs = kernel._pack_args(backend, kw, bound, specs, opts)
    assert list(sig) == ["qkv", "b", "a", "mixed_qkvz", "mixed_ba"] and set(sig.values()) == {"*bf16"}
    src = ASTSource(kernel, sig, constexprs=constants, attrs=attrs)
    ctx = ir.context()
    ir.load_dialects(ctx)
    backend.load_dialects(ctx)
    stages = {}
    backend.add_stages(stages, options, src.language)
    module = src.make_ir(target, options, backend.get_codegen_implementation(options), backend.get_module_map(), ctx)
    meta = dict(target=target, **vars(options))
    module = stages["ttir"](module, meta)
    before = str(module)
    counts = {"tt.load": 0, "tt.store": 0}
    def visit(op):
        name = op.get_name()
        if name in counts:
            counts[name] += 1
            assert op.get_num_operands() == (1 if name == "tt.load" else 2)
    module.walk(visit)
    assert counts == {"tt.load": 3, "tt.store": 3}
    with patch("triton.backends.ascend.utils.get_cann_version", return_value=(9, 2, 1)):
        after = stages["ttadapter"](module, meta)
    assert target.arch in after and "tt.load" not in after and "tt.store" not in after
    assert sorted(re.findall(r"tt\.tensor_kind\s*=\s*(\d+)", after)) == ["0", "0", "1", "1", "1"]
    (folder / "candidate.ttir").write_text(before)
    (folder / "candidate.mlir").write_text(after)
    return dict(signature=sig, ttir=counts, masked=0, grid=[32], core_parameter=False,
                ttir_sha256=hashlib.sha256(before.encode()).hexdigest(),
                adapter_sha256=hashlib.sha256(after.encode()).hexdigest())


if __name__ == "__main__":
    assert __debug__
    folder = Path(sys.argv[1])
    arch = platform.machine()
    prev = HERE.parent / "ir" / arch / "lower.json"
    baseline = json.loads(prev.read_text())
    assert baseline["ascend"] == source.REV
    assert baseline["backend"] == importlib.metadata.version("triton-ascend")
    with tempfile.TemporaryDirectory() as tmp:
        candidate = lower(producers(Path(tmp))[1], folder)
    report = dict(arch=arch, ascend=source.REV, backend=baseline["backend"], device_compile=False,
                  target=baseline["target"], assumed_cann_version="9.2.1",
                  baseline_manifest=hashlib.sha256(prev.read_bytes()).hexdigest(),
                  variants=dict(original=baseline["variants"]["original"], candidate=candidate))
    (folder / "lower.json").write_text(json.dumps(report, indent=2) + "\n")
