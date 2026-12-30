# SPDX-License-Identifier: Apache-2.0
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
import prepare
from prepare import joined
import torch
from triton._C.libtriton import ir
from triton.backends.ascend.compiler import AscendBackend
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import ASTSource
from triton.runtime.jit import create_function_from_signature


def main(out, root):
    assert __debug__ and importlib.metadata.version("triton-ascend") == "3.6.0.post3"
    with patch.object(joined, "HERE", prepare.HERE):
        t, op = joined.load(root, joined.src.load(root, False))
    fn = op._gather_single_with_slots
    target = GPUTarget("npu", "Ascend910B2", 0)
    backend = AscendBackend(target)
    bind = create_function_from_signature(fn.signature, fn.params, backend)
    evidence = json.loads((out / "bounded.json").read_text())["variants"]["candidate"]
    cases, abi = {}, None
    for mode, capacity, dirty in (("api", 2048, 1), ("offline", 8192, 3)):
        obj = prepare.tables(t, capacity)
        obj._num_dirty_rows = dirty
        batch = NS(idx_mapping=torch.tensor([2]), idx_mapping_np=[2], positions=torch.tensor([79]),
                   query_start_loc=torch.tensor([0, 1], dtype=torch.int32), num_reqs=1,
                   num_reqs_after_padding=1, num_tokens=1, num_tokens_after_padding=1,
                   has_prefill=False, num_draft_tokens=0)
        with patch.object(fn, "run") as launch:
            assert obj.try_prepare_single_attn(batch) is not None
        launch.assert_called_once()
        args, kw = launch.call_args.args, dict(launch.call_args.kwargs)
        grid = kw.pop("grid")
        assert grid == (2, prepare.grid_width(capacity, dirty)) and kw["PAD_ID"] == -1
        kw.pop("warmup", None)
        signature = [[list(x.shape), str(x.dtype)] for x in args if isinstance(x, torch.Tensor)]
        events = [e for e in evidence[mode]["launches"] if e["name"] == "joined"]
        assert len(args) == 12 and args[7] == 4 and args[11] == capacity
        assert events and events[0]["grid"] == list(grid)
        assert all(e["signature"] == signature and e["capacity"] == capacity and e["count_pitch"] == args[7]
                   for e in events)
        bound, specs, opts = bind(*args, **kw)
        options, sig, constants, attrs = fn._pack_args(backend, kw, bound, specs, opts)
        assert sig["capacity"] == "i32" and sig["count_pitch"] == "i32"
        if abi is not None:
            assert (sig, constants, attrs) == abi
        abi = (sig, constants, attrs)
        cases[mode] = dict(capacity=capacity, args=signature, grid=list(grid))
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
    assert counts["tt.store"] >= 4 and "tensor<512xi32>" in ttir and "tensor<1024xi32>" in ttir
    assert not (counts["tt.gather"] or counts["tt.reduce"])
    prior = prepare.HERE.parent / "evidence" / platform.machine() / "lower.json"
    previous = json.loads(prior.read_text())["variants"]["candidate"]
    assert sig == previous["signature"] and counts["tt.store"] == previous["ttir"]["tt.store"]
    assert counts["scf.for"] == previous["ttir"]["scf.for"] + 1
    with patch("triton.backends.ascend.utils.get_cann_version",return_value=(9,2,1)):
        adapter = stages["ttadapter"](mod,meta)
    assert target.arch in adapter and "tt.store" not in adapter
    (out/"candidate.ttir").write_text(ttir)
    (out/"candidate.mlir").write_text(adapter)
    candidate = dict(signature=sig, cases=cases, ttir=counts,
                     count_pitch=4,
                     ttir_sha256=hashlib.sha256(ttir.encode()).hexdigest(),
                     adapter_sha256=hashlib.sha256(adapter.encode()).hexdigest())
    report = dict(arch=platform.machine(), target=target.arch, backend="3.6.0.post3",
                  prior_sha256=hashlib.sha256(prior.read_bytes()).hexdigest(),
                  assumed_cann_version="9.2.1", device_compile=False, variants=dict(candidate=candidate))
    (out/"lower.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(sys.argv[1]), Path(tmp))
