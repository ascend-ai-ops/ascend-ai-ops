"""Replay the compact row factors and weight repeats on the caller's CPU views."""
import ctypes as ct
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

import torch

HERE = Path(__file__).resolve().parent
REPEAT = HERE.parent / "repeat"
spec = importlib.util.spec_from_file_location("norm_repeat_bridge", REPEAT / "bridge.py")
base = repeat = importlib.util.module_from_spec(spec)
spec.loader.exec_module(repeat)
COUNTERS = repeat.COUNTERS + ("brcb_calls", "brcb_read_elements", "brcb_written_elements",
                              "row_repeat_calls", "row_factor_reads", "row_written_elements")


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _compile(folder, tmp, name, tokens, item):
    code = (folder / f"{name}.cc").read_bytes()
    if (_sha(code) != item["sha256"]
            or _sha((REPEAT / "evidence" / f"{name}.cc").read_bytes()) != item["baseline_sha256"]
            or int(item["launch"]) != tokens or not item["ratio_1_2"]
            or item["tokens"] != tokens or item["heads_per_subblock"] != 16
            or item["pitch"] != (4096 if tokens == 1 else 12288)
            or item["auto_gm_indices"] or item["rint_sites"] != 1 or item["pipe_v_sites"] != 15
            or len(item["brcb_sites"]) != 1 or len(item["row_sites"]) != 2
            or len(item["repeat_sites"]) != 2 or len(item["scratch_sites"]) != 1
            or item["ub_bytes"] != 67008 or item["ub_capacity"] != 196352
            or item["removed_ub_bytes_per_task"] != 7680):
        raise ValueError(f"unexpected {name} compact kernel or launch metadata")
    # Retain the emitted kernel byte-for-byte. Exclude device headers and launch glue.
    body = code[code.index(b'extern "C" __global__'):code.index(b"void main_kernel_tiling()")]
    source = tmp / f"compact_{name}.cpp"
    source.write_bytes(b'#include <replay.h>\nnamespace norm::repeat::compact {\n' + body + b"\n}\n")
    target = source.with_suffix(".so")
    subprocess.run(["g++", "-std=c++20", "-O2", "-fno-fast-math", "-ffp-contract=off",
                    "-fno-strict-aliasing", "-fPIC", "-shared", "-Wl,-Bsymbolic", "-Wl,-z,defs",
                    "-I", HERE, f"-DNORM_TOKENS={tokens}", source, "-o", target], check=True)
    call = ct.CDLL(str(target.resolve())).replay_compact
    call.argtypes = [ct.c_void_p] * 4 + [ct.POINTER(ct.c_uint64)]
    call.restype = ct.c_int
    return call


def build(folder: Path, tmp: Path):
    report = json.loads((folder / "tile.json").read_text())
    if (report["platform"] != "A2" or report["dtype"] != "bfloat16"
            or report["accumulator"] != "float32" or report["eps"] != 1e-6
            or not report["norm_before_gate"] or report["activation"] != "silu"
            or report["device_compile"] or report["host_codegen"]):
        raise ValueError("incompatible gated RMSNorm manifest")
    row, weight = (HERE / "row.inc").read_bytes(), (REPEAT / "weight.inc").read_bytes()
    for data, key in ((row, "intrinsic_sha256"), (weight, "weight_sha256"),
                      (row + weight, "joined_sha256"),
                      ((HERE / "kernel.patch").read_bytes(), "patch_sha256"),
                      ((REPEAT / "kernel.patch").read_bytes(), "repeat_patch_sha256")):
        if _sha(data) != report[key]:
            raise ValueError(f"unexpected compact source digest for {key}")
    arguments = repeat.base._arguments(report["kernel_sha256"])
    tmp.mkdir(parents=True, exist_ok=True)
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
            raise RuntimeError(f"compact AIV replay failed for {tokens} tokens")
        # Read counts describe logical FP32 lanes. Physical UB traffic is device-specific.
        expected = [2*n, 2*n, tasks*128*2, 2*n, n, n, n, tasks, 32*tokens, 0, 2*tasks, 15*tasks,
                    2*tasks, n, n, tasks, 16*tasks, 128*tasks, 2*tasks, n, n]
        if counts[:] != expected:
            raise RuntimeError(f"unexpected compact traffic: {list(counts)}")
        return dict(zip(COUNTERS, counts, strict=True))

    return replay
