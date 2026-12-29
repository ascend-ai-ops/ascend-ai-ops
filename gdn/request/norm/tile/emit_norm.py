# SPDX-License-Identifier: MIT
"""Generate A2 AscendC and device TIR for two GDN gated RMSNorm signatures."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import re
import sys
from unittest.mock import patch

import tilelang
import torch

import kernel


HERE = Path(__file__).resolve().parent
PINNED = json.loads((HERE.parents[2] / "sources.json").read_text())["tilelang"]
RELEASE = "89a9364e47a341fffdd65ed94786b1d4f9b6a78c"
EXAMPLES = {
    "examples/normalization/rms_norm.py": "89f9148650f79f59f5208950e4a3932ccf4d8905",
    "examples/activation/silu.py": "20d375c6cc6bb6fb269de2ae5c3d7e78debc12f7",
}
WHEELS = {"aarch64": "0.1.4+ubuntu.24.3.cann910", "x86_64": "0.1.4+linux.cann910"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def emit(output, label, tokens):
    pitch, gate_rows = kernel.layout(tokens)
    fn = kernel.build(tokens)
    buffers = [fn.buffer_map[p] for p in fn.params]
    shapes = [[int(d) for d in buf.shape] for buf in buffers]
    assert shapes == [[tokens * 32, 128], [gate_rows, 128], [128], [tokens * 32, 128]]
    assert all(str(buf.dtype) == "bfloat16" for buf in buffers)

    # Select AscendStorageRewrite for A2 without a device runtime. Stop at source.
    with (patch("tilelang.utils.target.check_npu_availability", return_value=True) as select,
          tilelang.tvm.transform.PassContext(opt_level=3, config=kernel.PASS_CONFIGS)):
        artifact = tilelang.lower(fn, target="ascendc", platform="A2",
                                  enable_device_compile=False, enable_host_codegen=False)
        assert select.called

    code = artifact.kernel_source
    tir = artifact.device_mod.script()
    cc_path, tir_path = output / f"{label}.cc", output / f"{label}.tir"
    cc_path.write_text(code)
    tir_path.write_text(tir)
    lowered = artifact.device_mod["main"]
    attrs = lowered.attrs
    auto = [int(i) for i in attrs["auto_gm_indices"]] if "auto_gm_indices" in attrs else []
    compact = re.sub(r"\s+", "", code)
    launch, = re.findall(r"<<<(.+?),nullptr,stream>>>", compact)
    handles = re.findall(r"\bGM_ADDR\s+(\w+)", code)
    copies = [line.strip() for line in code.splitlines() if re.search(r"copy_(gm_to_|\w+_to_gm)", line)]
    scratch = [line.strip() for line in code.splitlines()
               if "tl::ascend::Broadcast<" in line or "tl::ascend::reduce_sum<" in line]
    layout = re.findall(r"ascend_ub\.GetWithOffset<(\w+)>\((\d+),\s*(\d+)\)", code)
    widths = {"bfloat16_t": 2, "float": 4, "uint8_t": 1}
    high = max(int(pos) + int(count) * widths[ty] for ty, count, pos in layout)
    capacity, = re.findall(r"InitBuffer\(ascend_ub,\s*(\d+)\)", code)
    ratio = "KERNEL_TYPE_MIX_AIC_1_2" in code and "GetSubBlockIdx()" in code
    print(label, "launch", launch, "GM", handles, "auto", auto, "UB", high,
          *copies, *scratch, sep="\n", flush=True)

    assert ratio and int(launch) == tokens and "voidmain_kernel(" in compact
    assert handles == ["x_handle", "z_handle", "weight_handle", "out_handle"]
    assert len(lowered.params) == 4 and not auto and high <= int(capacity)
    assert len(copies) == 4 and tir.count("copy_gm_to_ub<") == 3 and tir.count("copy_ub_to_gm<") == 1
    for source in ("x", "z", "weight"):
        assert sum(bool(re.search(rf"\b{source}\[", line)) and "copy_gm_to_ub<" in line
                   for line in copies) == 1
    assert sum("copy_ub_to_gm<" in line and "out[" in line for line in copies) == 1
    assert len(scratch) == 3 and all("tmp_ub[" in line for line in scratch)
    for op in ("reduce_sum<float,16,128,-1>", "Broadcast<float,2,0,false>",
               "Broadcast<float,2,1,false>", "AscendC::Sqrt(", "AscendC::Exp("):
        assert compact.count(op) == 1, op
    assert code.count("AscendC::Div(") == 2 and code.count("CAST_NONE") == 3
    assert code.count("CAST_RINT") == 1
    return dict(sha256=sha(cc_path), tir_sha256=sha(tir_path), tokens=tokens, pitch=pitch,
                launch=launch, ratio_1_2=ratio, heads_per_subblock=16, shapes=shapes,
                gm_handles=handles, auto_gm_indices=auto, tir_params=len(lowered.params),
                copy_sites=copies, scratch_sites=scratch, ub_bytes=high, ub_capacity=int(capacity),
                ub_layout=[dict(dtype=ty, elements=int(n), offset=int(p)) for ty, n, p in layout],
                rint_sites=code.count("CAST_RINT"))


def main(output):
    if not __debug__:
        raise RuntimeError("source checks require Python assertions")
    arch = platform.machine()
    version = importlib.metadata.version("tilelang")
    assert version == WHEELS[arch] and not hasattr(torch, "npu")
    output.mkdir(parents=True, exist_ok=True)
    report = dict(arch=arch, repo=PINNED["repo"], rev=PINNED["rev"], release=RELEASE,
                  version=version, platform="A2", device_compile=False, host_codegen=False,
                  example_blobs=EXAMPLES, kernel_sha256=sha(HERE / "kernel.py"),
                  dtype="bfloat16", accumulator="float32", eps=1e-6,
                  norm_before_gate=True, activation="silu")
    for label, tokens in (("prefill", 64), ("decode", 1)):
        report[label] = emit(output, label, tokens)
    (output / "tile.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
