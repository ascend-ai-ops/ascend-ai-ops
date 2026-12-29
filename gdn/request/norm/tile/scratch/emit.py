# SPDX-License-Identifier: MIT
"""Apply the A2 header and kernel patches before importing the TileLang compiler."""
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parent / "compact" / "evidence"
SOURCE = HERE.parent / "kernel.py"
LICENSE = HERE.parents[3] / "LICENSE.tilelang"
RELEASE = "89a9364e47a341fffdd65ed94786b1d4f9b6a78c"
HEADER = Path("tl_templates/ascend/common.h")
BLOB = "bb5c485db9081462a4e31fd606558dcd78565d8a"
CALL = "tl::ascend::scale_rows_columns<16, 128>(x32[0], inv[0], w32[0], square[0]);"
BARRIER = "AscendC::PipeBarrier<PIPE_V>();"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def blob(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def prepare(root, output, report):
    dist = importlib.metadata.distribution("tilelang")
    assert dist.version == report["version"] and report["release"] == RELEASE
    installed = Path(dist.locate_file("tilelang/src")) / HEADER
    data = installed.read_bytes() if installed.is_file() else b""
    report["wheel_template_blob"] = blob(data) if data else None
    # A wheel tag alone is not a content pin. Always use the exact public blob.
    if blob(data) != BLOB:
        url = f"https://raw.githubusercontent.com/tile-ai/tilelang-ascend/{RELEASE}/src/{HEADER}"
        data = subprocess.check_output(["curl", "-fsSL", "--retry", "3", "--max-time", "45", url])
    assert blob(data) == BLOB
    header = root / "src" / HEADER
    header.parent.mkdir(parents=True)
    header.write_bytes(data)
    source = root / "kernel.py"
    shutil.copyfile(SOURCE, source)
    for name in ("common.patch", "kernel.patch"):
        subprocess.run(["git", "apply", "--unidiff-zero", "--whitespace=error", HERE / name],
                       cwd=root, check=True)
    patched = header.read_bytes()
    start = patched.index(b"template <typename T>\nCATLASS_DEVICE void brcb(")
    end = patched.index(b"template <typename T>\nCATLASS_DEVICE void\nmul_mask(", start)
    scale = patched[start:end]
    assert scale.startswith(data[start:data.index(b"template <typename T>\nCATLASS_DEVICE void\nmul_mask(", start)])
    assert scale.count(b"AscendC::Brcb<T>") == 1 and scale.count(b"scale_rows_columns(") == 1
    assert scale.count(BARRIER.encode()) == 3 and scale.count(b"AscendC::Mul(") == 4
    (output / HEADER).parent.mkdir(parents=True, exist_ok=True)
    (output / HEADER).write_bytes(patched)
    (output / "scale.inc").write_bytes(scale)
    shutil.copyfile(LICENSE, output / LICENSE.name)
    report.update(template_blob=BLOB, template_original_sha256=hashlib.sha256(data).hexdigest(),
                  template_sha256=sha(header), scale_sha256=sha(output / "scale.inc"),
                  template_patch_sha256=sha(HERE / "common.patch"), license_sha256=sha(LICENSE),
                  patch_sha256=sha(HERE / "kernel.patch"), patched_kernel_sha256=sha(source))
    print("wheel header", report["wheel_template_blob"], "selected header", BLOB, flush=True)
    # The generated unit includes this path relative to the unit itself. Pin
    # the same root for the AscendC include search before TileLang is imported.
    os.environ["TL_TEMPLATE_PATH"] = str(output)
    import tilelang
    from tilelang.env import TILELANG_TEMPLATE_PATH
    import torch
    assert not hasattr(torch, "npu")
    assert Path(TILELANG_TEMPLATE_PATH).resolve() == output and (output / HEADER).read_bytes() == patched
    spec = importlib.util.spec_from_file_location("shared_scratch_norm", source)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return tilelang, mod, scale.decode()


def layout(original, code):
    def buffers(text):
        matches = re.findall(r"auto (\w+) = ascend_ub\.GetWithOffset<(\w+)>\((\d+),\s*(\d+)\)", text)
        assert len(matches) == text.count("ascend_ub.GetWithOffset") == len({m[0] for m in matches})
        return {name: (dtype, int(count), int(offset)) for name, dtype, count, offset in matches}

    old, new = buffers(original), buffers(code)
    assert list(new) == [k for k in old if k not in ("factors", "denom")]
    assert old["factors"] == ("float", 128, 37824) and old["denom"] == ("float", 2048, 38336)
    assert new["square"] == ("float", 2048, 25344) and new["inv"] == ("float", 16, 37760)
    assert new["x32"] == ("float", 2048, 8448) and new["w32"] == ("float", 128, 24832)
    sizes = {"float": 4, "bfloat16_t": 2, "uint8_t": 1}
    high, items = 0, []
    for name, (dtype, n, pos) in new.items():
        ty, count, start = old[name]
        assert (ty, count) == (dtype, n) and pos == start - (8704 if start > 38336 else 0)
        assert pos == high and pos % 32 == 0
        high += sizes[dtype] * n
        items.append(dict(dtype=dtype, elements=n, offset=pos))
    assert high == 58304
    return high, items


def validate(original, code, tir, scale):
    # Compare untouched statements as emitted. Never transform compiler output.
    def parts(text, work):
        header, rest = text.split("auto x_ub = ascend_ub.")
        _, kernel = rest.split("auto vid = AscendC::GetSubBlockIdx();")
        before, rest = kernel.split("AscendC::Div(inv[0], one[0], norm[0], 16);")
        middle, gate = rest.split(f"AscendC::Muls({work}[0], z32[0],")
        return (header, before, gate.split(f"{work}[0]")), middle.strip()

    prior, _ = parts(original, "denom")
    current, middle = parts(code, "square")
    assert current == prior and "".join(middle.split()) == "".join(CALL.split()) + "{"
    assert code.startswith(f'#include "{HEADER}"\n') and code.count("scale_rows_columns") == 1
    assert not re.search(r"\b(factors|weights|denom)\b", tir + code)
    assert tir.count("ascend_src_code") == 1 and "ascend_broadcast" not in tir
    opaque, = [s for s in tir.splitlines() if "ascend_src_code" in s]
    accesses = re.findall(r'T\.tvm_access_ptr\(T\.type_annotation\("float32"\),(\w+),0,(\d+),(\d+)\)',
                          "".join(opaque.split()))
    assert accesses == [("x32", "2048", "3"), ("inv", "16", "1"),
                        ("w32", "128", "1"), ("square", "128", "3")]
    assert code.count(BARRIER) == 12 and code.count(BARRIER) + scale.count(BARRIER) == 15
    assert code.count("CAST_RINT") == 1 and code.count("CAST_NONE") == 3
    assert "tl::ascend::Broadcast<" not in code and "KERNEL_TYPE_MIX_AIC_1_2" in code


def emit(tilelang, mod, output, label, tokens, scale, baseline):
    archived = EVIDENCE / f"{label}.cc"
    assert sha(archived) == baseline["sha256"] and baseline["ub_bytes"] == 67008
    original = archived.read_text()
    fn = mod.build(tokens)
    buffers = [fn.buffer_map[p] for p in fn.params]
    assert [[int(d) for d in b.shape] for b in buffers] == baseline["shapes"]
    assert all(str(b.dtype) == "bfloat16" for b in buffers)
    with (patch("tilelang.utils.target.check_npu_availability", return_value=True) as select,
          tilelang.tvm.transform.PassContext(opt_level=3, config=mod.PASS_CONFIGS)):
        artifact = tilelang.lower(fn, target="ascendc", platform="A2",
                                  enable_device_compile=False, enable_host_codegen=False)
        assert select.called
    code, tir = artifact.kernel_source, artifact.device_mod.script()
    cc, script = output / f"{label}.cc", output / f"{label}.tir"
    cc.write_text(code)
    script.write_text(tir)
    launch, = re.findall(r"<<<(.+?),nullptr,stream>>>", "".join(code.split()))
    capacity, = re.findall(r"InitBuffer\(ascend_ub,\s*(\d+)\)", code)
    lowered = artifact.device_mod["main"]
    attrs = lowered.attrs
    auto = [int(i) for i in attrs["auto_gm_indices"]] if "auto_gm_indices" in attrs else []
    assert not auto and len(lowered.params) == 4
    assert int(launch) == baseline["tokens"] == tokens and baseline["ratio_1_2"]
    assert baseline["pitch"] == mod.layout(tokens)[0] and baseline["heads_per_subblock"] == 16
    assert int(capacity) == baseline["ub_capacity"] == 196352
    assert re.findall(r"\bGM_ADDR\s+(\w+)", code) == baseline["gm_handles"]
    copies = [s.strip() for s in code.splitlines() if re.search(r"copy_(gm_to_|\w+_to_gm)", s)]
    assert copies == baseline["copy_sites"]
    scratch = [s.strip() for s in code.splitlines() if "tl::ascend::reduce_sum<" in s]
    assert scratch == baseline["scratch_sites"] and len(scratch) == 1
    validate(original, code, tir, scale)
    high, buffers = layout(original, code)
    brcb = [s.strip() for s in scale.splitlines() if "brcb<float>(" in s]
    muls = [s.strip() for s in scale.splitlines() if "AscendC::Mul(" in s]
    assert len(brcb) == 1 and len(muls) == 4
    print(label, "UB", high, "launch", launch, CALL, flush=True)
    return dict(baseline, sha256=sha(cc), tir_sha256=sha(script), baseline_sha256=baseline["sha256"],
                launch=launch, ub_bytes=high, ub_layout=buffers, removed_ub_bytes_per_task=67008 - high,
                brcb_sites=brcb, row_sites=muls[:2], repeat_sites=muls[2:], helper_site=CALL,
                inline_pipe_v_sites=scale.count(BARRIER), pipe_v_sites=code.count(BARRIER) + scale.count(BARRIER))


def main(output):
    if not __debug__:
        raise RuntimeError("scratch validation requires assertions")
    output.mkdir(parents=True, exist_ok=True)
    path = EVIDENCE / platform.machine() / "tile.json"
    baseline = json.loads(path.read_text())
    assert baseline["platform"] == "A2" and baseline["arch"] == platform.machine()
    assert sha(SOURCE) == baseline["kernel_sha256"] and baseline["repo"] == "tile-ai/tilelang-ascend"
    keys = ("arch", "repo", "rev", "release", "version", "platform", "example_blobs", "kernel_sha256",
            "dtype", "accumulator", "eps", "norm_before_gate", "activation")
    report = {k: baseline[k] for k in keys}
    report.update(emitter_sha256=sha(Path(__file__)), baseline_manifest_sha256=sha(path),
                  device_compile=False, host_codegen=False)
    with tempfile.TemporaryDirectory() as tmp:
        tilelang, mod, scale = prepare(Path(tmp), output, report)
        for label, tokens in (("prefill", 64), ("decode", 1)):
            report[label] = emit(tilelang, mod, output, label, tokens, scale, baseline[label])
    (output / "tile.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
