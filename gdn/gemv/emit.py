"""Emit the BF16 vector GEMV and paired projection for A2 without a device."""
import hashlib
import importlib.metadata
import importlib.util
import inspect
import json
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
from unittest.mock import patch

import tilelang
import torch

HERE = Path(__file__).resolve().parent
PINNED = json.loads((HERE.parent / "sources.json").read_text())["tilelang"]
SOURCE = "examples/gemv/example_gemv_v.py"
RAW_SHA = "f01f121a97998784451541ea02a6533d410e43766e3f92fa4fb7e40083b4d2bb"
PATCHED_SHA = "f59553f2b8c5fb76367d7edcf24e4880e8d5d927922e86b565880cb0cc415e0f"
PATCH = HERE / "tile.patch"
WHEELS = {"aarch64": "0.1.4+ubuntu.24.3.cann910", "x86_64": "0.1.4+linux.cann910"}
N, K, BN, BK = 18432, 2560, 64, 128


def sha(data):
    return hashlib.sha256(data).hexdigest()


def prepare(root):
    url = f"https://raw.githubusercontent.com/{PINNED['repo']}/{PINNED['rev']}/{SOURCE}"
    raw = subprocess.check_output(["curl", "-fsSL", "--max-time", "45", "--retry", "3", url])
    if sha(raw) != RAW_SHA:
        raise ValueError("unexpected upstream GEMV source")
    path = root / SOURCE
    path.parent.mkdir(parents=True)
    path.write_bytes(raw)
    subprocess.run(["git", "apply", "--unidiff-zero", PATCH], cwd=root, check=True)
    if sha(path.read_bytes()) != PATCHED_SHA:
        raise ValueError("unexpected patched GEMV source")
    spec = importlib.util.spec_from_file_location("gemv_vector", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def emit(mod, output, label):
    paired = label == "paired"
    build = mod.paired_gemv if paired else mod.simple_gemv
    args = () if paired else (N, K, BN, BK, "bfloat16", "float32")
    func = inspect.unwrap(build)(*args)
    buffers = [func.buffer_map[p] for p in func.params]
    shapes = [[int(d) for d in buf.shape] for buf in buffers]
    assert shapes == [[K], [N, K], [N // 2 if paired else N]]
    assert all(str(buf.dtype) == "bfloat16" for buf in buffers)
    # Select the A2 storage policy. Stop before CANN compilation and launch.
    with (patch("tilelang.utils.target.check_npu_availability", return_value=True) as select,
          tilelang.tvm.transform.PassContext(opt_level=3, config=mod.pass_configs)):
        artifact = tilelang.lower(func, target="ascendc", platform="A2",
                                  enable_device_compile=False, enable_host_codegen=False)
        assert select.called
    code, tir = artifact.kernel_source, artifact.device_mod.script()
    (output / f"{label}.cc").write_text(code)
    (output / f"{label}.tir").write_text(tir)
    lowered = artifact.device_mod["main"]
    attrs = lowered.attrs
    auto = [int(i) for i in attrs["auto_gm_indices"]] if "auto_gm_indices" in attrs else []
    launch, = re.findall(r"<<<(.+?),nullptr,stream>>>", re.sub(r"\s+", "", code))
    handles = re.findall(r"\bGM_ADDR\s+(\w+)", code)
    sites = [s.strip() for s in code.splitlines() if re.search(r"copy_(gm_to_|[\w]+_to_gm)", s)]
    # Offset high-water mark includes the reduction scratch if emitted. It
    # is distinct from the capacity reserved by the generated pipe template.
    layout = re.findall(r"ascend_ub\.GetWithOffset<(\w+)>\((\d+),\s*(\d+)\)", code)
    widths = {"bfloat16_t": 2, "half": 2, "float": 4, "uint8_t": 1, "int32_t": 4}
    ub = max(int(offset) + int(count) * widths[ty] for ty, count, offset in layout)
    capacity, = re.findall(r"InitBuffer\(ascend_ub,\s*(\d+)\)", code)
    print(label, "launch", launch, "GM", handles, "auto", auto, "UB", ub, *sites, sep="\n", flush=True)
    return dict(sha256=sha(code.encode()), tir_sha256=sha(tir.encode()), launch=launch,
                output_elements=shapes[-1][0], tir_params=len(lowered.params),
                auto_gm_indices=auto, gm_handles=handles, copy_sites=sites,
                tir_load_sites=tir.count("copy_gm_to_ub<"), tir_store_sites=tir.count("copy_ub_to_gm<"),
                ub_bytes=ub, ub_capacity=int(capacity), rint_sites=code.count("CAST_RINT"),
                ratio_1_2="KERNEL_TYPE_MIX_AIC_1_2" in code and "GetSubBlockIdx()" in code,
                aiv_exp_sites=code.count("AscendC::Exp("))


def validate(item, paired):
    assert item["gm_handles"] == ["x_handle", "A_handle", "y_handle"]
    assert item["tir_params"] == 3 and not item["auto_gm_indices"]
    assert item["ratio_1_2"] and int(item["launch"]) * 2 * BN == item["output_elements"]
    assert item["ub_bytes"] <= item["ub_capacity"]
    assert item["rint_sites"] == (3 if paired else 1)
    assert item["aiv_exp_sites"] == int(paired)
    reads = [s for s in item["copy_sites"] if "copy_gm_to_ub<" in s]
    writes = [s for s in item["copy_sites"] if "copy_ub_to_gm<" in s]
    assert len(reads) + len(writes) == len(item["copy_sites"])
    assert item["tir_store_sites"] == len(writes) == 1 and re.search(r"\by\[", writes[0])
    assert item["tir_load_sites"] == len(reads) == (3 if paired else 2)
    assert sum(bool(re.search(r"\bx\[", s)) for s in reads) == 1
    assert sum(bool(re.search(r"\bA\[", s)) for s in reads) == (2 if paired else 1)


def main(output):
    arch = platform.machine()
    version = importlib.metadata.version("tilelang")
    assert version == WHEELS[arch] and not hasattr(torch, "npu")
    output.mkdir(parents=True, exist_ok=True)
    report = dict(arch=arch, repo=PINNED["repo"], rev=PINNED["rev"], version=version,
                  platform="A2", device_compile=False, raw_sha256={SOURCE: RAW_SHA},
                  patched_sha256={SOURCE: PATCHED_SHA}, patch_sha256=sha(PATCH.read_bytes()),
                  shape=dict(M=1, N=N, K=K, block_N=BN, block_K=BK), dtype="bfloat16")
    with tempfile.TemporaryDirectory() as tmp:
        mod = prepare(Path(tmp))
        for label in ("original", "paired"):
            report[label] = emit(mod, output, label)
    (output / "gemv.json").write_text(json.dumps(report, indent=2) + "\n")
    for label in ("original", "paired"):
        validate(report[label], label == "paired")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("validation requires assertions")
    main(Path(sys.argv[1]).resolve())
