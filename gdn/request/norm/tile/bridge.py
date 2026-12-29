"""Replay the two emitted A2 norm bodies on the caller's CPU tensor views."""
import ast
import ctypes as ct
import hashlib
import json
from pathlib import Path
import subprocess

import torch

HERE = Path(__file__).resolve().parent
COUNTERS = ("x_read_bytes", "z_read_bytes", "weight_read_bytes", "out_write_bytes",
            "rounded_elements", "written_elements", "z_checked_elements", "aiv_tasks",
            "reduced_rows", "broadcast_calls", "set_flags", "barriers")


def _arguments(sha256):
    # Use the emitter's view construction even in a CPU env without TileLang.
    path = HERE / "kernel.py"
    code = path.read_bytes()
    if hashlib.sha256(code).hexdigest() != sha256:
        raise ValueError("norm kernel.py differs from the emission manifest")
    funcs = [node for node in ast.parse(code).body if isinstance(node, ast.FunctionDef)
             and node.name in ("layout", "arguments")]
    env = {"torch": torch}
    exec(compile(ast.Module(body=funcs, type_ignores=[]), str(path), "exec"), env)
    return env["arguments"]


def _compile(folder, tmp, name, tokens, item):
    code = (folder / f"{name}.cc").read_bytes()
    if (hashlib.sha256(code).hexdigest() != item["sha256"]
            or int(item["launch"]) != tokens or not item["ratio_1_2"]
            or item["tokens"] != tokens or item["heads_per_subblock"] != 16
            or item["pitch"] != (4096 if tokens == 1 else 12288)
            or item["auto_gm_indices"] or item["rint_sites"] != 1):
        raise ValueError(f"unexpected {name} A2 code or launch metadata")
    # Keep the generated kernel byte-for-byte, excluding only device headers
    # and the CANN host launch code. Isolate the two identically named symbols.
    body = code[code.index(b'extern "C" __global__'):code.index(b"void main_kernel_tiling()")]
    source = tmp / f"norm_{name}.cpp"
    source.write_bytes(b'#include "replay.h"\nnamespace norm {\n' + body + b"\n}\n")
    target = source.with_suffix(".so")
    subprocess.run(["g++", "-std=c++20", "-O2", "-fno-fast-math", "-ffp-contract=off",
                    "-fno-strict-aliasing", "-fPIC", "-shared", "-Wl,-Bsymbolic", "-Wl,-z,defs",
                    "-I", HERE, f"-DNORM_TOKENS={tokens}", source, "-o", target], check=True)
    call = ct.CDLL(str(target.resolve())).replay_norm
    call.argtypes = [ct.c_void_p] * 4 + [ct.POINTER(ct.c_uint64)]
    call.restype = ct.c_int
    return call


def build(folder: Path, tmp: Path):
    report = json.loads((folder / "tile.json").read_text())
    if (report["platform"] != "A2" or report["dtype"] != "bfloat16"
            or report["accumulator"] != "float32" or report["eps"] != 1e-6
            or not report["norm_before_gate"] or report["activation"] != "silu"):
        raise ValueError("incompatible gated RMSNorm manifest")
    arguments = _arguments(report["kernel_sha256"])
    tmp.mkdir(parents=True, exist_ok=True)
    kernels = {tokens: _compile(folder, tmp, name, tokens, report[name])
               for name, tokens in (("prefill", 64), ("decode", 1))}

    def replay(x, z, w, out):
        tensors = x, z, w, out
        if any(t.device.type != "cpu" or t.layout != torch.strided or t.is_neg()
               for t in tensors):
            raise ValueError("expected ordinary CPU tensor views")
        views = arguments(*tensors)
        ptrs = [v.data_ptr() for v in views]
        if ptrs != [t.data_ptr() for t in tensors]:
            raise ValueError("norm argument changed the input or output view address")
        tokens = x.shape[0]
        n = tokens * 4096
        span = (tokens - 1) * 12288 + 4096
        if [v.numel() for v in views] != [n, span, 128, n] or not all(
                v.is_contiguous() and v.dtype == torch.bfloat16 for v in views):
            raise ValueError("incompatible norm argument spans")
        counts = (ct.c_uint64 * len(COUNTERS))()
        if kernels[tokens](*ptrs, counts):
            raise RuntimeError(f"norm AIV replay failed for {tokens} tokens")
        tasks = 2 * tokens
        expected = [2*n, 2*n, tasks*128*2, 2*n, n, n, n, tasks, 32*tokens, 2*tasks]
        if counts[:len(expected)] != expected:
            raise RuntimeError(f"unexpected norm traffic: {list(counts)}")
        return dict(zip(COUNTERS, counts, strict=True))

    return replay
