# SPDX-License-Identifier: MIT
"""Generate the A2 column-weight repeat variant, retaining the original ABI."""
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from unittest.mock import patch

import tilelang
import torch


HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parents[1] / "evidence"
SOURCE = HERE.parent / "kernel.py"
DELTA = HERE / "kernel.patch"
INTRINSIC = HERE / "weight.inc"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(root):
    src = root / "kernel.py"
    shutil.copyfile(SOURCE, src)
    subprocess.run(["git", "apply", "--unidiff-zero", "--whitespace=error", DELTA],
                   cwd=root, check=True)
    spec = importlib.util.spec_from_file_location("repeat_norm", src)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod, sha(src)


def ub(code):
    declarations = re.findall(
        r"auto (\w+) = ascend_ub\.GetWithOffset<(\w+)>\((\d+),\s*(\d+)\)", code)
    assert len(declarations) == code.count("ascend_ub.GetWithOffset")
    assert len({name for name, *_ in declarations}) == len(declarations)
    return {name: (ty, int(n), int(pos)) for name, ty, n, pos in declarations}


def validate_layout(original, candidate):
    old, new = ub(original), ub(candidate)
    assert old["weights"] == ("float", 2048, 46016)
    assert new.keys() == old.keys() - {"weights"}
    assert new["x32"] == ("float", 2048, 8448) and new["w32"] == ("float", 128, 24832)
    widths = {"float": 4, "bfloat16_t": 2, "uint8_t": 1}
    end, layout = 0, []
    for name, (dtype, n, start) in new.items():
        ty, size, pos = old[name]
        assert (dtype, n) == (ty, size)
        assert start == (pos - 8192 if pos > old["weights"][2] else pos)
        assert start >= end and start % 32 == 0
        end = start + n * widths[dtype]
        layout.append(dict(dtype=dtype, elements=n, offset=start))
    assert end == 74688
    return end, layout


def validate_body(original, candidate, fragment):
    # The opaque intrinsic names two UB variables. Verify every surrounding
    # operation, the AIV scope, and the complete launch, not just those names.
    def split(code):
        prefix, rest = code.split("auto x_ub = ascend_ub.")
        _, body = rest.split("auto vid = AscendC::GetSubBlockIdx();")
        before, rest = body.split("AscendC::Mul(x32[0], x32[0], factors[0], 2048);")
        middle, after = rest.split("AscendC::Muls(denom[0], z32[0],")
        return (prefix, before, after), "".join(middle.split())

    original_context, old = split(original)
    context, new = split(candidate)
    assert original_context == context
    assert old.startswith("tl::ascend::Broadcast<float,2,0,false>(weights[0],w32[0],")
    assert old.endswith("AscendC::PipeBarrier<PIPE_V>();AscendC::Mul(x32[0],x32[0],weights[0],2048);{")
    # The trailing brace begins the unchanged block around the gate negation.
    assert new == "".join(fragment.split()) + "{"
    assert candidate.count("AscendC::PipeBarrier<PIPE_V>();") == original.count("AscendC::PipeBarrier<PIPE_V>();")
    assert candidate.count("AscendC::BinaryRepeatParams") == 1
    sites = [line.strip() for line in candidate.splitlines() if "AscendC::Mul(" in line and "w32[" in line]
    assert len(sites) == 2
    return sites


def emit(mod, output, label, tokens, baseline):
    archived = EVIDENCE / f"{label}.cc"
    assert sha(archived) == baseline["sha256"]
    original = archived.read_text()
    fragment = INTRINSIC.read_text()
    fn = mod.build(tokens, fragment)
    buffers = [fn.buffer_map[p] for p in fn.params]
    shapes = [[int(d) for d in buf.shape] for buf in buffers]
    assert shapes == baseline["shapes"] and all(str(b.dtype) == "bfloat16" for b in buffers)
    with (patch("tilelang.utils.target.check_npu_availability", return_value=True) as select,
          tilelang.tvm.transform.PassContext(opt_level=3, config=mod.PASS_CONFIGS)):
        artifact = tilelang.lower(fn, target="ascendc", platform="A2",
                                  enable_device_compile=False, enable_host_codegen=False)
        assert select.called
    code, tir = artifact.kernel_source, artifact.device_mod.script()
    cc_path, tir_path = output / f"{label}.cc", output / f"{label}.tir"
    cc_path.write_text(code)
    tir_path.write_text(tir)
    compact = "".join(code.split())
    launch, = re.findall(r"<<<(.+?),nullptr,stream>>>", compact)
    handles = re.findall(r"\bGM_ADDR\s+(\w+)", code)
    copies = [s.strip() for s in code.splitlines() if re.search(r"copy_(gm_to_|\w+_to_gm)", s)]
    scratch = [s.strip() for s in code.splitlines()
               if "tl::ascend::Broadcast<" in s or "tl::ascend::reduce_sum<" in s]
    print(label, "launch", launch, *copies, *scratch, sep="\n", flush=True)
    lowered = artifact.device_mod["main"]
    attrs = lowered.attrs
    auto = [int(i) for i in attrs["auto_gm_indices"]] if "auto_gm_indices" in attrs else []
    assert len(lowered.params) == 4 and not auto
    assert "KERNEL_TYPE_MIX_AIC_1_2" in code and int(launch) == tokens
    assert handles == baseline["gm_handles"] and copies == baseline["copy_sites"]
    assert scratch == baseline["scratch_sites"][:2] and len(scratch) == 2
    assert "Broadcast<float,2,1,false>" in compact and "Broadcast<float,2,0,false>" not in compact
    assert code.count("CAST_RINT") == 1 and code.count("CAST_NONE") == 3
    assert not re.search(r"\bweights\b", tir + code)
    assert tir.count("ascend_src_code") == 1 and tir.count("ascend_broadcast") == 1
    # These access descriptors must survive alongside the code string.
    opaque = "".join(tir.split("ascend_src_code", 1)[1].split("ascend_muls", 1)[0].split())
    assert "x32,0,2048,3)" in opaque and "w32,0,128,1)" in opaque
    high, layout = validate_layout(original, code)
    repeats = validate_body(original, code, fragment)
    capacity, = re.findall(r"InitBuffer\(ascend_ub,\s*(\d+)\)", code)
    assert high + 8192 == baseline["ub_bytes"] and int(capacity) == baseline["ub_capacity"]
    print(label, "UB", high, *repeats, sep="\n", flush=True)
    return dict(sha256=sha(cc_path), tir_sha256=sha(tir_path), tokens=tokens, pitch=mod.layout(tokens)[0],
                launch=launch, ratio_1_2=True, heads_per_subblock=16, shapes=shapes, gm_handles=handles,
                auto_gm_indices=auto, tir_params=len(lowered.params), copy_sites=copies, scratch_sites=scratch,
                ub_bytes=high, ub_capacity=int(capacity), ub_layout=layout, rint_sites=code.count("CAST_RINT"),
                baseline_sha256=baseline["sha256"], repeat_sites=repeats,
                pipe_v_sites=code.count("AscendC::PipeBarrier<PIPE_V>();"),
                removed_ub_bytes_per_task=baseline["ub_bytes"] - high)


def main(output):
    if not __debug__:
        raise RuntimeError("repeat checks require Python assertions")
    arch = platform.machine()
    path = EVIDENCE / arch / "tile.json"
    baseline = json.loads(path.read_text())
    assert arch == baseline["arch"] and baseline["platform"] == "A2"
    assert sha(SOURCE) == baseline["kernel_sha256"]
    assert importlib.metadata.version("tilelang") == baseline["version"] and not hasattr(torch, "npu")
    output.mkdir(parents=True, exist_ok=True)
    keys = ("arch", "repo", "rev", "release", "version", "platform", "example_blobs",
            "dtype", "accumulator", "eps", "norm_before_gate", "activation")
    report = {key: baseline[key] for key in keys}
    report.update(kernel_sha256=sha(SOURCE), patch_sha256=sha(DELTA), intrinsic_sha256=sha(INTRINSIC),
                  emitter_sha256=sha(Path(__file__)), baseline_manifest_sha256=sha(path),
                  device_compile=False, host_codegen=False)
    with tempfile.TemporaryDirectory() as tmp:
        mod, report["patched_kernel_sha256"] = prepare(Path(tmp))
        for label, tokens in (("prefill", 64), ("decode", 1)):
            report[label] = emit(mod, output, label, tokens, baseline[label])
    (output / "tile.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
