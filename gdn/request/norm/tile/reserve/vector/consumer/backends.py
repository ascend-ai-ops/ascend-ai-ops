# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Compile the pinned original Ascend adapter and replay the A2 generated vector units."""
import ctypes as ct
from hashlib import sha256
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from unittest.mock import patch

import torch

HERE = Path(__file__).resolve().parent
VECTOR, RESERVE, TILE, NORM = HERE.parents[:4]
ARCH = platform.machine()
sys.path.insert(0, str(NORM / "native"))
from adapter import ENTRY, MemRef, I32, I64, PASSES, host


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def upstream(root, n, report):
    tag = f"original{n}"
    folder = NORM / "evidence"
    raw = folder / (tag + ".mlir")
    item = read(folder / ARCH / "lower.json")["variants"][tag]
    fmt = read(folder / "source-format.json")[raw.name]
    assert digest(raw) == fmt["stored_sha256"]
    spaces = fmt["trailing_spaces_by_line"]
    text = "".join(line + spaces.get(str(i), "") + "\n"
                   for i, line in enumerate(raw.read_text().splitlines(), 1))
    assert sha256(text.encode()).hexdigest() == fmt["raw_sha256"] == item["adapter_sha256"]
    pitch, blocks = (4096, 1) if n == 1 else (12288, 32)
    assert item["grid"] == [blocks, 1] and item["stride_z_token"] == pitch
    ll, lib = root / (tag + ".ll"), root / (tag + ".so")
    intermediate = subprocess.check_output(["mlir-opt-19", *("--" + p for p in PASSES)],
                                           input=host(text, True).encode())
    subprocess.run(["mlir-translate-19", "--mlir-to-llvmir", "-o", ll], input=intermediate, check=True)
    assert "fptrunc" in ll.read_text() and "bfloat" in ll.read_text()
    subprocess.run(["clang-19", "-O2", "-fPIC", "-shared", "-ffp-contract=off", "-rtlib=compiler-rt",
                    "-Wl,-Bsymbolic,-z,defs", ll, "-L/usr/lib/llvm-19/lib", "-Wl,-rpath,/usr/lib/llvm-19/lib",
                    "-lmlir_c_runner_utils", "-lm", "-o", lib], check=True)
    fn = getattr(ct.CDLL(str(lib)), "_mlir_ciface_" + ENTRY)
    fn.argtypes = [ct.POINTER(MemRef)] * 7 + [I64]*4 + [I32, I32, ct.c_float] + [I32]*6
    fn.restype = None
    report[tag] = dict(adapter=fmt["raw_sha256"], llvm=digest(ll), blocks=blocks, pitch=pitch)

    def execute(x, z, w, out):
        assert x.shape == z.shape == out.shape == (n, 32, 128) and w.shape == (128,)
        assert all(t.is_contiguous() and t.dtype == torch.bfloat16 for t in (x, w, out))
        assert z.dtype == x.dtype and z.stride()[1:] == (128, 1) and (n == 1 or z.stride(0) == pitch)
        rstd = torch.full((n + 2, 32), -123.)
        args = [torch.zeros(64, dtype=torch.uint8), torch.zeros(64, dtype=torch.uint8),
                x, out, w, z, rstd[1:-1]]
        params = [MemRef(t.data_ptr(), t.data_ptr(), 0, t.numel(), 1) for t in args]
        params[5].size = (n - 1) * pitch + 4096
        for pid in range(blocks):
            fn(*(ct.byref(d) for d in params), 128, 128, 128, pitch, 32*n, 128, 1e-6,
               blocks, 1, 1, pid, 0, 0)
        assert all(not t.count_nonzero() for t in args[:2]) and (rstd[[0, -1]] == -123.).all()
        torch.testing.assert_close(rstd[1:-1], torch.rsqrt(x.float().square().mean(-1) + 1e-6),
                                   rtol=4e-6, atol=4e-6)
        return out
    return execute


def vector(root, report, load):
    # The worker and the archived AIV harness each have a module named check.
    with patch.dict(sys.modules), patch.object(sys, "path", [str(VECTOR), str(RESERVE), *sys.path]):
        for name in ("check", "prepare", "bridge", "native", "emit", "units"):
            sys.modules.pop(name, None)
        model = load("gdn_aiv_units", VECTOR / "run.py")
    emit = model.emit
    record = VECTOR / "evidence" / ARCH / "vector.json"
    info = read(record)
    prior = RESERVE / "evidence" / ARCH / "reserve.json"
    assert info["stage"] == "verified" and info["prior"] == digest(prior)
    assert info["aiv_replayed"] == 158 and info["ub_bytes"] == 58304
    original = TILE / "scratch/evidence"
    manifest = original / ARCH / "tile.json"
    assert read(prior)["tile_sha256"] == digest(manifest)
    data = subprocess.check_output(["curl", "-fsSL", "--max-time", "45", "--retry", "3",
        f"https://raw.githubusercontent.com/tile-ai/tilelang-ascend/{emit.RELEASE}/src/{emit.HEADER}"])
    assert emit.blob(data) == emit.BLOB
    base = root / "src"
    header = base / emit.HEADER
    header.parent.mkdir(parents=True)
    header.write_bytes(data)
    subprocess.run(["git", "apply", "--whitespace=error", TILE / "scratch/common.patch"], cwd=root, check=True)
    patched = header.read_bytes()
    start = patched.index(b"template <typename T>\nCATLASS_DEVICE void brcb(")
    end = patched.index(b"template <typename T>\nCATLASS_DEVICE void\nmul_mask(", start)
    (base / "scale.inc").write_bytes(patched[start:end])
    shutil.copyfile(emit.LICENSE, base / emit.LICENSE.name)
    shutil.copyfile(manifest, base / "tile.json")
    pins = {}
    for label, _ in model.SHAPES:
        shutil.copyfile(original / (label + ".cc"), base / (label + ".cc"))
        pins[label] = dict(sha256=info["kernels"][label]["sha256"],
                           baseline_sha256=read(prior)["kernels"][label]["baseline_sha256"])
    report.update(vector=digest(record), units=pins, header=digest(header))
    return model.build_replay(base, VECTOR / "evidence/generated", root / "aiv", pins)
