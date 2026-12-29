# SPDX-License-Identifier: MIT
"""Generate the A2 row-block variant on top of the archived weight-repeat kernel."""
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

import tilelang
import torch


HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parent / "repeat" / "evidence"
DELTA = HERE / "kernel.patch"
ROW = HERE / "row.inc"
spec = importlib.util.spec_from_file_location("repeat_emitter", EVIDENCE.parent / "emit.py")
repeat = importlib.util.module_from_spec(spec)
spec.loader.exec_module(repeat)
sha = repeat.sha


def prepare(root, baseline):
    _, previous = repeat.prepare(root)
    assert previous == baseline["patched_kernel_sha256"]
    subprocess.run(["git", "apply", "--unidiff-zero", "--whitespace=error", DELTA],
                   cwd=root, check=True)
    source = root / "kernel.py"
    spec = importlib.util.spec_from_file_location("compact_norm", source)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod, sha(source)


def layout(original, code):
    old, new = repeat.ub(original), repeat.ub(code)
    assert list(new) == list(old)
    assert old["factors"] == ("float", 2048, 37824)
    assert new["factors"] == ("float", 128, 37824)
    assert new["inv"] == ("float", 16, 37760)
    assert new["x32"] == ("float", 2048, 8448) and new["w32"] == ("float", 128, 24832)
    sizes = {"float": 4, "bfloat16_t": 2, "uint8_t": 1}
    high, buffers = 0, []
    for name, (dtype, n, start) in new.items():
        ty, count, offset = old[name]
        if name != "factors":
            assert (dtype, n) == (ty, count)
            assert start == offset - (7680 if offset > old["factors"][2] else 0)
        assert start == high and start % 32 == 0
        high = start + n * sizes[dtype]
        buffers.append(dict(dtype=dtype, elements=n, offset=start))
    assert high == 67008
    return high, buffers


def body(original, code, fragment, baseline):
    def split(text):
        header, rest = text.split("auto x_ub = ascend_ub.")
        _, kernel = rest.split("auto vid = AscendC::GetSubBlockIdx();")
        before, rest = kernel.split("AscendC::Div(inv[0], one[0], norm[0], 16);")
        middle, after = rest.split("AscendC::Muls(denom[0], z32[0],")
        return (header, before, after), "".join(middle.split())

    context, old = split(original)
    candidate, new = split(code)
    assert candidate == context and "KERNEL_TYPE_MIX_AIC_1_2" in code
    assert old.count("tl::ascend::Broadcast<float,2,1,false>") == 1
    assert old.count("AscendC::Mul(x32[0],x32[0],factors[0],2048);") == 1
    # The final opening brace belongs to the unchanged gate negation.
    assert new == "".join(fragment.split()) + "{"
    assert "tl::ascend::Broadcast<" not in code and code.count("AscendC::BinaryRepeatParams") == 2
    assert code.count("AscendC::PipeBarrier<PIPE_V>();") == baseline["pipe_v_sites"] == 15
    assert code.count("CAST_RINT") == 1 and code.count("CAST_NONE") == 3
    lines = [s.strip() for s in code.splitlines()]
    brcb = [s for s in lines if "AscendC::Brcb<" in s]
    rows = [s for s in lines if "AscendC::Mul(" in s and "factors[" in s]
    weights = [s for s in lines if "AscendC::Mul(" in s and "w32[" in s]
    assert len(brcb) == 1 and len(rows) == 2 and weights == baseline["repeat_sites"]
    scratch = [s for s in lines if "tl::ascend::reduce_sum<" in s]
    assert scratch == baseline["scratch_sites"][:1] and len(scratch) == 1
    return brcb, rows, scratch


def emit(mod, output, label, tokens, fragment, baseline):
    archived = EVIDENCE / f"{label}.cc"
    assert sha(archived) == baseline["sha256"] and baseline["ub_bytes"] == 74688
    original = archived.read_text()
    fn = mod.build(tokens, fragment)
    buffers = [fn.buffer_map[p] for p in fn.params]
    assert [[int(dim) for dim in buf.shape] for buf in buffers] == baseline["shapes"]
    assert all(str(buf.dtype) == "bfloat16" for buf in buffers)
    with (patch("tilelang.utils.target.check_npu_availability", return_value=True) as select,
          tilelang.tvm.transform.PassContext(opt_level=3, config=mod.PASS_CONFIGS)):
        artifact = tilelang.lower(fn, target="ascendc", platform="A2",
                                  enable_device_compile=False, enable_host_codegen=False)
        assert select.called
    code, tir = artifact.kernel_source, artifact.device_mod.script()
    cc_path, tir_path = output / f"{label}.cc", output / f"{label}.tir"
    cc_path.write_text(code)
    tir_path.write_text(tir)
    launch, = re.findall(r"<<<(.+?),nullptr,stream>>>", "".join(code.split()))
    capacity, = re.findall(r"InitBuffer\(ascend_ub,\s*(\d+)\)", code)
    handles = re.findall(r"\bGM_ADDR\s+(\w+)", code)
    copies = [s.strip() for s in code.splitlines() if re.search(r"copy_(gm_to_|\w+_to_gm)", s)]
    lowered = artifact.device_mod["main"]
    attrs = lowered.attrs
    auto = [int(i) for i in attrs["auto_gm_indices"]] if "auto_gm_indices" in attrs else []
    assert len(lowered.params) == 4 and not auto
    assert baseline["ratio_1_2"] and int(launch) == baseline["tokens"] == tokens
    assert mod.layout(tokens)[0] == baseline["pitch"] and baseline["heads_per_subblock"] == 16
    assert handles == baseline["gm_handles"] and copies == baseline["copy_sites"]
    assert int(capacity) == baseline["ub_capacity"] == 196352
    assert not re.search(r"\bweights\b", tir + code)
    assert "ascend_broadcast" not in tir and tir.count("ascend_src_code") == 1
    assert 'factors = T.allocate([128], "float32", "shared.ub")' in tir
    opaque, = [s for s in tir.splitlines() if "ascend_src_code" in s]
    accesses = re.findall(r'T\.tvm_access_ptr\(T\.type_annotation\("float32"\),(\w+),0,(\d+),(\d+)\)',
                          "".join(opaque.split()))
    assert accesses == [("x32", "2048", "3"), ("inv", "16", "1"),
                        ("factors", "128", "3"), ("w32", "128", "1")]
    high, buffers = layout(original, code)
    brcb, rows, scratch = body(original, code, fragment, baseline)
    print(label, "launch", launch, "UB", high, *brcb, *rows, sep="\n", flush=True)
    return dict(baseline, sha256=sha(cc_path), tir_sha256=sha(tir_path), launch=launch,
                baseline_sha256=baseline["sha256"], ub_bytes=high, ub_layout=buffers,
                brcb_sites=brcb, row_sites=rows, scratch_sites=scratch,
                removed_ub_bytes_per_task=baseline["ub_bytes"] - high)


def main(output):
    if not __debug__:
        raise RuntimeError("compact checks require Python assertions")
    arch = platform.machine()
    path = EVIDENCE / arch / "tile.json"
    baseline = json.loads(path.read_text())
    assert baseline["arch"] == arch and baseline["platform"] == "A2"
    assert importlib.metadata.version("tilelang") == baseline["version"] and not hasattr(torch, "npu")
    assert sha(repeat.SOURCE) == baseline["kernel_sha256"]
    assert sha(repeat.DELTA) == baseline["patch_sha256"]
    assert sha(repeat.INTRINSIC) == baseline["intrinsic_sha256"]
    assert not baseline["device_compile"] and not baseline["host_codegen"]
    fragment = ROW.read_bytes() + repeat.INTRINSIC.read_bytes()
    output.mkdir(parents=True, exist_ok=True)
    labels = (("prefill", 64), ("decode", 1))
    report = {k: v for k, v in baseline.items() if k not in ("prefill", "decode")}
    report.update(patch_sha256=sha(DELTA), intrinsic_sha256=sha(ROW),
                  repeat_patch_sha256=sha(repeat.DELTA), weight_sha256=sha(repeat.INTRINSIC),
                  joined_sha256=hashlib.sha256(fragment).hexdigest(),
                  emitter_sha256=sha(Path(__file__)), repeat_emitter_sha256=sha(Path(repeat.__file__)),
                  baseline_manifest_sha256=sha(path))
    with tempfile.TemporaryDirectory() as tmp:
        mod, report["patched_kernel_sha256"] = prepare(Path(tmp), baseline)
        for label, tokens in labels:
            report[label] = emit(mod, output, label, tokens, fragment.decode(), baseline[label])
    (output / "tile.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
