# SPDX-License-Identifier: MIT
"""Compile the two backend units and verify the exact AIV host-only delta."""
from difflib import unified_diff
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
VECTOR = HERE.parent
CONSUMER = VECTOR / "consumer"
sys.path.insert(0, str(VECTOR))
import run as vector

ARCH, SHAPES = vector.ARCH, vector.SHAPES
sha = vector.emit.sha
verify_schedule = vector.verify_unit
DELTA = HERE / "host.patch"


def archived(report):
    prior = VECTOR.parent / "evidence" / ARCH / "reserve.json"
    record = VECTOR / "evidence" / ARCH / "vector.json"
    receipt = CONSUMER / "evidence" / ARCH / "feedback.json"
    reserve, old, result = (json.loads(p.read_bytes()) for p in (prior, record, receipt))
    assert reserve["arch"] == old["arch"] == result["arch"] == ARCH
    assert old["stage"] == "verified" and sha(prior) == old["prior"]
    assert result["equal_request"] and result["first_difference"] is None
    assert result["padded"]["zero_tail"] and result["padded"]["disabled_reached_triton"]
    assert result["counts"] == old["counts"] and not result["device_execution"]
    steps = [s["n"] for s in result["signatures"]]
    assert steps == result["triton_calls"] == [64] + [1] * 15
    source = result["sources"]
    assert source["vector"] == sha(record) and source["header"] == old["original"]["template_sha256"]
    assert source["binding"] == sha(CONSUMER / "binding.py")
    assert source["patch"] == sha(CONSUMER / "consumer.patch")
    for label, n in SHAPES:
        unit = VECTOR / "evidence/generated" / f"{label}.cc"
        assert sha(unit) == source["units"][label]["sha256"] == old["kernels"][label]["sha256"]
        assert old["kernels"][label]["tokens"] == n
    report.update(feedback=sha(receipt), vector=sha(record), reserve=sha(prior),
                  reused_request=True, launches=len(steps), previous_binding=source["binding"])
    return reserve, old


def verify_host(mixed, generated, tokens):
    # Only the comparison oracle changes. Do not edit anything produced by the compiler.
    label, = [label for label, n in SHAPES if tokens == n]
    reference = (VECTOR / "evidence/generated" / f"{label}.cc").read_bytes().decode()
    original_plan, plan = verify_schedule(mixed, reference, tokens)
    expected = reference
    for old, new in (
        ("#include <runtime/rt_ffts.h>\n", ""),
        (", uint64_t fftsAddr) {\n", ") {\n"),
        ("  uint32_t fftsLen{0};\n  uint64_t fftsAddr{0};\n  rtGetC2cCtrlAddr(&fftsAddr, &fftsLen);\n", ""),
        ("out_handle, fftsAddr);\n", "out_handle);\n"),
    ):
        assert expected.count(old) == 1
        expected = expected.replace(old, new)
    assert generated == expected, f"{label}: changes outside the four permitted edits"
    assert not any(s in generated for s in ("ffts", "rtGetC2cCtrlAddr", "aclrtGetHardwareSyncAddr"))
    assert generated.count('extern "C" void call(uint8_t* x_handle, uint8_t* z_handle, '
                           'uint8_t* weight_handle, uint8_t* out_handle, aclrtStream stream) {') == 1
    assert generated.count(f"main_kernel<<<{2*tokens}, nullptr, stream>>>("
                           "x_handle, z_handle, weight_handle, out_handle);") == 1
    assert vector.launch(generated) == plan
    return original_plan, plan


def binding_patch(root, out, report, old):
    # Keep the original binding usable with its own, unchanged pair of kernels.
    name = "vllm_ascend/ops/tilelang/gdn_a2_norm.py"
    target = root / name
    target.parent.mkdir(parents=True)
    shutil.copyfile(CONSUMER / "binding.py", target)
    before = target.read_bytes().decode()
    after = before.replace("# delivery/evidence/*/delivery.json, manifest.generated.*.vector.sha256",
                           "# host.json, kernels.*.sha256")
    for label, n in SHAPES:
        line = f'    {n}: "{old["kernels"][label]["sha256"]}",'
        assert after.count(line) == 1
        after = after.replace(line, f'    {n}: "{report["kernels"][label]["sha256"]}",')
    delta = out / "binding.patch"
    delta.write_text("".join(unified_diff(before.splitlines(True), after.splitlines(True),
                                          f"a/{name}", f"b/{name}", n=1)))
    subprocess.run(["git", "apply", "--whitespace=error", delta], cwd=root, check=True)
    assert target.read_bytes() == after.encode()
    report.update(binding_patch=sha(delta), binding=sha(target))
    subprocess.run(["git", "apply", "--reverse", delta], cwd=root, check=True)
    assert sha(target) == report["previous_binding"]


def main(root, out):
    out.mkdir(exist_ok=True)
    report = dict(arch=ARCH, patch=sha(DELTA), sources=vector.native.SOURCES, kernels={},
                  device_compile=False, device_execution=False, device_timing=False)

    def checkpoint(stage):
        report["stage"] = stage
        (out / "host.json").write_text(json.dumps(report, indent=2) + "\n")
        print(stage, flush=True)

    checkpoint("checking the archived independent requests")
    reserve, old = archived(report)
    checkpoint("reconstructing the verified vector generator")
    tl, kernel, files, _ = vector.stage(root, out, reserve, report)
    for key in ("allowlist", "original", "codegen_h", "patches"):
        assert report[key] == old[key], key
    assert {p.name: sha(p) for p in files} == old["units"]
    source = root / "tilelang"
    subprocess.run(["git", "apply", "--whitespace=error", DELTA], cwd=source, check=True)
    with patch.object(vector, "verify_unit", verify_host):
        vector.generate(root, out, tl, kernel, files, reserve, report, checkpoint)
    assert report["units"]["rt_mod_ascend.cc"] == old["units"]["rt_mod_ascend.cc"]
    for key in ("libs", "abi", "native_calls", "same_layout_fallback"):
        assert report[key] == old[key], key

    checkpoint("verifying each complete exported unit and the binding pins")
    for label, _ in SHAPES:
        item = report["kernels"][label]
        prior = old["kernels"][label]
        # The printed TIR, offsets, mixed baseline and both task plans are identical.
        assert json.loads(json.dumps(item)) == dict(prior, sha256=item["sha256"])
        generated = (out / f"{label}.cc").read_bytes()
        archived_unit = (VECTOR / "evidence/generated" / f"{label}.cc").read_bytes()
        assert sha256(generated).hexdigest() == item["sha256"] != prior["sha256"]
        body = generated.split(b") {\n", 1)[1].split(b"void main_kernel_tiling()", 1)[0]
        assert body == archived_unit.split(b") {\n", 1)[1].split(b"void main_kernel_tiling()", 1)[0]
        assert b"AscendC::TPipe pipe;" in body and b"pipe.Destroy();" in body
        assert body.count(b"ascend_ub.GetWithOffset") == 14
        item.update(body_sha256=sha256(body).hexdigest(), original_vector_sha256=prior["sha256"])
    subprocess.run(["git", "apply", "--reverse", DELTA], cwd=source, check=True)
    assert {p.name: sha(p) for p in files} == old["units"]
    binding_patch(root, out, report, old)
    report.update(old_address_queries=report["launches"], new_address_queries=0)
    checkpoint("verified")


if __name__ == "__main__":
    assert __debug__
    vector.torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp), Path(sys.argv[1]).resolve())
