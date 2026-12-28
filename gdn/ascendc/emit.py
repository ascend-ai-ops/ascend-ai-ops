"""Offline A2 source generation. Never compile a device binary or launch it."""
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
from unittest.mock import patch

import torch
import tilelang

HERE = Path(__file__).resolve().parents[1]
RELEASE = "89a9364e47a341fffdd65ed94786b1d4f9b6a78c"
KERNEL = "examples/xllm_kernels/fused_gdn_gating.py"
UTILS = "examples/xllm_kernels/utils.py"
PINNED = json.loads((HERE / "sources.json").read_text())["tilelang"]
SHA = {KERNEL: PINNED["sha256"][KERNEL],
       UTILS: "01afb20dd8ad6b440f76b9b20b3943adc7875917fa7061a2a2aa41712a26582f"}


def emit(source, output, label, capacity=64):
    spec = importlib.util.spec_from_file_location(label, source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[label] = module
    spec.loader.exec_module(module)
    assert module.MAX_VEC_CORE_NUM == 48 and module.VEC_NUM == 2
    f = module.build_fused_gdn_gating_kernel(batch_size=64, compile_max_batch=capacity, num_heads=32)
    # phase.OptimizeForTarget selects AscendStorageRewrite(is_npu=...) via
    # this query. Set its policy for the target without installing torch-npu.
    with (patch("tilelang.utils.target.check_npu_availability", return_value=True) as select,
          tilelang.tvm.transform.PassContext(opt_level=3, config=module.DEFAULT_ASCEND_PASS_CONFIGS)):
        artifact = tilelang.lower(f, target="ascendc", platform="A2")
        assert select.called
    code = artifact.kernel_source
    (output / (label + ".cc")).write_text(code)
    compact = re.sub(r"\s+", "", code)
    sites = [s.strip() for s in code.splitlines() if any(x in s for x in (
        "KERNEL_TASK_TYPE_DEFAULT", "GetBlockIdx", "GetSubBlockIdx", "<<<", "copy_gm_to_ub<",
        "copy_ub_to_ub<", "Broadcast<", "auto tmp_ub", "cid = cid /"))]
    print(label, *sites, sep="\n", flush=True)
    return dict(sha256=hashlib.sha256(code.encode()).hexdigest(), source_sites=sites,
                launch=re.findall(r"<<<(.+?),nullptr,stream>>>", compact), capacity=capacity,
                ratio_1_2="KERNEL_TYPE_MIX_AIC_1_2" in code,
                sub_block="GetSubBlockIdx()" in code,
                divides_block=bool(re.search(r"(\w+)=\1/2;", compact)),
                row_copy_sites=compact.count("copy_ub_to_ub<"),
                broadcast_sites=compact.count("Broadcast<float,2,0,false>"),
                broadcast_tmp=sum("tmp_ub[" in line and "Broadcast<" in line for line in sites),
                bf16_tiles=len(re.findall(r"copy_gm_to_ub<bfloat16_t,32,32(?:,|>)", compact)))


def main(output):
    assert __debug__ and not hasattr(torch, "npu")
    report = dict(arch=platform.machine(), release=RELEASE, kernel_sources=SHA,
                  version=importlib.metadata.version("tilelang"), platform="A2",
                  npu_storage_policy=True, device_compile=False, simulated_vector_cores=48,
                  patch_sha256=hashlib.sha256((HERE / "tilelang-tasks.patch").read_bytes()).hexdigest())
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for path, digest in SHA.items():
            url = f"https://raw.githubusercontent.com/{PINNED['repo']}/{RELEASE}/{path}"
            data = subprocess.check_output(["curl", "-fsSL", "--max-time", "45", "--retry", "3", url])
            assert hashlib.sha256(data).hexdigest() == digest
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            (root / path).write_bytes(data)
        sys.path.insert(0, str((root / KERNEL).parent))
        report["original"] = emit(root / KERNEL, output, "original")
        subprocess.run(["git", "apply", HERE / "tilelang-tasks.patch"], cwd=root, check=True)
        report["candidate"] = emit(root / KERNEL, output, "candidate")
        broadcast = HERE / "ascendc/tilelang-broadcast.patch"
        report["broadcast_patch_sha256"] = hashlib.sha256(broadcast.read_bytes()).hexdigest()
        subprocess.run(["git", "apply", broadcast], cwd=root, check=True)
        report["broadcast"] = emit(root / KERNEL, output, "broadcast")
        # Same 32-row tiles, but the large capacity keeps all 48 launch blocks.
        report["reserved"] = emit(root / KERNEL, output, "reserved", 262144)
        live = HERE / "ascendc/tilelang-live-grid.patch"
        report["live_patch_sha256"] = hashlib.sha256(live.read_bytes()).hexdigest()
        subprocess.run(["git", "apply", live], cwd=root, check=True)
        report["live"] = emit(root / KERNEL, output, "live", 262144)
        # A host-side change must preserve every generated device statement.
        reserved, current = [(output / (label + ".cc")).read_text() for label in ("reserved", "live")]
        def without_launch(text):
            return re.sub(r"<<<[^\n]+?,\s*nullptr,\s*stream>>>", "<<<...>>>", text)
        assert without_launch(reserved) == without_launch(current)
        report["common_source_sha256"] = hashlib.sha256(without_launch(current).encode()).hexdigest()
    (output / "ascendc.json").write_text(json.dumps(report, indent=2) + "\n")
    assert report["reserved"]["launch"] == ["48"]
    live_extent, = report["live"]["launch"]
    assert "num_batches" in live_extent
    for item in (report["reserved"], report["live"]):
        assert item["broadcast_tmp"] == item["bf16_tiles"] == 2
    for name, blocks in (("original", "48"), ("candidate", "1"), ("broadcast", "1")):
        item = report[name]
        assert item["launch"] == [blocks] and item["ratio_1_2"] and item["sub_block"], item
        assert item["bf16_tiles"] == 2, item
        assert item["divides_block"]
        if name == "broadcast":
            assert item["broadcast_sites"] == item["broadcast_tmp"] == 2 and item["row_copy_sites"] == 0
        else:
            assert item["row_copy_sites"] == 2 and item["broadcast_sites"] == 0


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("validation requires assertions")
    main(Path(sys.argv[1]).resolve())
