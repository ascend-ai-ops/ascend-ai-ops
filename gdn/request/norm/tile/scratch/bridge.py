# SPDX-License-Identifier: MIT
"""Compile the checked header excerpt and complete generated AIV body together."""
import ctypes as ct
import importlib.util
import json
from pathlib import Path
import platform
import subprocess

import torch


HERE = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


base = load("compact_norm_bridge", HERE.parent / "compact/bridge.py")
emit = load("scratch_header_source", HERE / "emit.py")
COUNTERS = base.COUNTERS


def _header(folder, tmp, report):
    for path, key in ((folder / emit.HEADER, "template_sha256"), (folder / "scale.inc", "scale_sha256"),
                      (HERE / "common.patch", "template_patch_sha256"), (HERE / "kernel.patch", "patch_sha256"),
                      (HERE / "emit.py", "emitter_sha256"), (emit.LICENSE, "license_sha256"),
                      (folder / emit.LICENSE.name, "license_sha256"),
                      (emit.EVIDENCE / platform.machine() / "tile.json", "baseline_manifest_sha256")):
        if emit.sha(path) != report[key]:
            raise ValueError(f"unexpected source digest for {key}")
    patched = (folder / emit.HEADER).read_bytes()
    start = patched.index(b"template <typename T>\nCATLASS_DEVICE void brcb(")
    end = patched.index(b"template <typename T>\nCATLASS_DEVICE void\nmul_mask(", start)
    if patched[start:end] != (folder / "scale.inc").read_bytes():
        raise ValueError("scale.inc is not the complete patched header excerpt")
    # Authenticate the excerpt against the locked public blob and local patch.
    prior = tmp / "src" / emit.HEADER
    prior.parent.mkdir(parents=True, exist_ok=True)
    prior.write_bytes(patched)
    subprocess.run(["git", "apply", "--reverse", "--whitespace=error", HERE / "common.patch"],
                   cwd=tmp, check=True)
    if (emit.blob(prior.read_bytes()) != emit.BLOB or report["template_blob"] != emit.BLOB
            or emit.sha(prior) != report["template_original_sha256"]):
        raise ValueError("public TileLang header or template patch changed")
    (tmp / "scale.inc").write_bytes(patched[start:end])


def _compile(folder, tmp, name, tokens, item):
    source = folder / f"{name}.cc"
    original = emit.EVIDENCE / source.name
    script = folder / f"{name}.tir"
    if (emit.sha(source) != item["sha256"] or emit.sha(script) != item["tir_sha256"]
            or emit.sha(original) != item["baseline_sha256"] or int(item["launch"]) != tokens
            or not item["ratio_1_2"] or item["tokens"] != tokens or item["heads_per_subblock"] != 16
            or item["pitch"] != (4096 if tokens == 1 else 12288) or item["auto_gm_indices"]
            or item["rint_sites"] != 1 or item["helper_site"] != emit.CALL
            or item["pipe_v_sites"] != 15 or item["inline_pipe_v_sites"] != 3
            or item["ub_bytes"] != 58304 or item["ub_capacity"] != 196352
            or item["removed_ub_bytes_per_task"] != 8704):
        raise ValueError(f"unexpected scratch input or launch metadata for {name}")
    code = source.read_bytes()
    emit.validate(original.read_text(), code.decode(), script.read_text(), (tmp / "scale.inc").read_text())
    if emit.layout(original.read_text(), code.decode()) != (item["ub_bytes"], item["ub_layout"]):
        raise ValueError("inconsistent scratch layout")
    body = code[code.index(b'extern "C" __global__'):code.index(b"void main_kernel_tiling()")]
    cpp = tmp / f"scratch_{name}.cpp"
    cpp.write_bytes(b'#include <replay.h>\nnamespace norm::repeat::compact::scratch {\n' + body + b"\n}\n")
    target = cpp.with_suffix(".so")
    subprocess.run(["g++", "-std=c++20", "-O2", "-fno-fast-math", "-ffp-contract=off",
                    "-fno-strict-aliasing", "-fPIC", "-shared", "-Wl,-Bsymbolic", "-Wl,-z,defs",
                    "-I", tmp, "-I", HERE, f"-DNORM_TOKENS={tokens}", cpp, "-o", target], check=True)
    call = ct.CDLL(str(target.resolve())).replay_scratch
    call.argtypes = [ct.c_void_p] * 4 + [ct.POINTER(ct.c_uint64)]
    call.restype = ct.c_int
    return call


def build(folder: Path, tmp: Path):
    if not __debug__:
        raise RuntimeError("scratch validation requires assertions")
    report = json.loads((folder / "tile.json").read_text())
    if (report["arch"] != platform.machine() or report["release"] != emit.RELEASE
            or report["platform"] != "A2" or report["dtype"] != "bfloat16"
            or report["accumulator"] != "float32" or report["eps"] != 1e-6
            or not report["norm_before_gate"] or report["activation"] != "silu"
            or report["device_compile"] or report["host_codegen"]):
        raise ValueError("incompatible gated RMSNorm manifest")
    arguments = base.repeat.base._arguments(report["kernel_sha256"])
    tmp.mkdir(parents=True, exist_ok=True)
    _header(folder, tmp, report)
    kernels = {tokens: _compile(folder, tmp, name, tokens, report[name])
               for name, tokens in (("prefill", 64), ("decode", 1))}

    def replay(x, z, w, out):
        tensors = x, z, w, out
        if any(t.device.type != "cpu" or t.layout != torch.strided or t.is_neg() for t in tensors):
            raise ValueError("expected ordinary CPU tensor views")
        views = arguments(*tensors)
        ptrs = [v.data_ptr() for v in views]
        tokens = x.shape[0]
        tasks, n = 2 * tokens, tokens * 4096
        span = (tokens - 1) * 12288 + 4096
        if (ptrs != [t.data_ptr() for t in tensors] or [v.numel() for v in views] != [n, span, 128, n]
                or not all(v.is_contiguous() and v.dtype == torch.bfloat16 for v in views)):
            raise ValueError("incompatible norm argument addresses or spans")
        counts = (ct.c_uint64 * len(COUNTERS))()
        if kernels[tokens](*ptrs, counts):
            raise RuntimeError(f"scratch AIV replay failed for {tokens} tokens")
        expected = [2*n, 2*n, tasks*128*2, 2*n, n, n, n, tasks, 32*tokens, 0, 2*tasks, 15*tasks,
                    2*tasks, n, n, tasks, 16*tasks, 128*tasks, 2*tasks, n, n]
        if counts[:] != expected:
            raise RuntimeError(f"unexpected scratch traffic: {list(counts)}")
        return dict(zip(COUNTERS, counts, strict=True))

    return replay
