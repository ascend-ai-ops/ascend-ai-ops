"""Host lowering of real 910B2 decode graphs. Strip only device metadata."""
import ctypes as ct
from hashlib import sha256
import json
from pathlib import Path
import platform
import re
import subprocess

import torch

EVIDENCE = Path(__file__).resolve().parents[1] / "evidence"
ARCH = platform.machine()
ENTRY = "_layer_norm_fwd_1pass_kernel_npu"
I32, I64 = ct.c_int32, ct.c_int64
PASSES = ("convert-elementwise-to-linalg", "empty-tensor-to-alloc-tensor", "one-shot-bufferize",
          "promote-buffers-to-stack=max-alloc-size-in-bytes=65536", "convert-linalg-to-loops",
          "expand-strided-metadata", "lower-affine", "convert-scf-to-cf", "llvm-request-c-wrappers",
          "convert-math-to-llvm", "finalize-memref-to-llvm", "convert-arith-to-llvm",
          "convert-cf-to-llvm", "convert-func-to-llvm", "reconcile-unrealized-casts")


class MemRef(ct.Structure):
    _fields_ = [("allocated", ct.c_void_p), ("aligned", ct.c_void_p),
                ("offset", I64), ("size", I64), ("stride", I64)]


def restore(label):
    name = label + ".mlir"
    info = json.loads((EVIDENCE / "source-format.json").read_text())[name]
    code = (EVIDENCE / name).read_bytes()
    assert sha256(code).hexdigest() == info["stored_sha256"]
    spaces = info["trailing_spaces_by_line"]
    source = "".join(line + spaces.get(str(i), "") + "\n"
                     for i, line in enumerate(code.decode().splitlines(), 1))
    src = json.loads((EVIDENCE / ARCH / "lower.json").read_text())["variants"][label]
    assert sha256(source.encode()).hexdigest() == info["raw_sha256"] == src["adapter_sha256"]
    assert src["grid"] == [1, 1] and src["stride_z_token"] == 4096
    return source


def host(source, stats):
    module, fn, body = source.split("\n", 2)
    assert module.startswith('module attributes {hacc.target = #hacc.target<"Ascend910B2">')
    assert fn.startswith("  func.func @" + ENTRY + "(") and fn.endswith("} {")
    args = re.sub(r" \{tt\.tensor_kind = [01] : i32\}", "", fn.split("(", 1)[1].split(")", 1)[0])
    signature = ["memref<?xi8>"]*2 + ["memref<?xbf16>"]*4 + ["memref<?xf32>"]*stats
    signature += ["i64"]*4 + ["i32", "i32", "f32"] + ["i32"]*6
    assert [a.split(": ", 1)[1] for a in args.split(", ")] == signature
    for removal in (" {hivm.unlikely_condition}", " {ExtractedLoadOrStore, hivm.parallel_loop}"):
        body = body.replace(removal, "")
    assert "hivm" not in body and body.count("arith.truncf") == body.count("linalg.reduce") == 1
    return "module {\n  func.func @" + ENTRY + "(" + args + ") {\n" + body


def compile_kernel(tmp, label):
    stats = label == "original1"
    assert stats or label == "candidate1"
    source = restore(label)
    base = tmp / label
    mlir, llvm, ir, lib = [base.with_suffix(ext) for ext in (".mlir", ".llvm.mlir", ".ll", ".so")]
    mlir.write_text(host(source, stats))
    subprocess.run(["mlir-opt-19", mlir, *("--" + p for p in PASSES), "-o", llvm], check=True)
    subprocess.run(["mlir-translate-19", "--mlir-to-llvmir", llvm, "-o", ir], check=True)
    assert "fptrunc" in ir.read_text() and "bfloat" in ir.read_text()
    subprocess.run(["clang-19", "-O2", "-fPIC", "-shared", "-ffp-contract=off", "-rtlib=compiler-rt",
                    "-Wl,-Bsymbolic,-z,defs", ir, "-L/usr/lib/llvm-19/lib", "-Wl,-rpath,/usr/lib/llvm-19/lib",
                    "-lmlir_c_runner_utils", "-lm", "-o", lib], check=True)
    fn = getattr(ct.CDLL(str(lib.resolve())), "_mlir_ciface_" + ENTRY)
    fn.argtypes = [ct.POINTER(MemRef)] * (6+stats) + [I64]*4 + [I32, I32, ct.c_float] + [I32]*6
    fn.restype = None

    def call(x, z, w):
        assert x.shape == z.shape == (1, 32, 128) and z.stride() == (4096, 128, 1)
        assert all(t.is_contiguous() and t.dtype == torch.bfloat16 for t in (x, z, w))
        assert w.shape == (128,)
        buf = torch.full((3, 32, 128), -111., dtype=torch.bfloat16)
        y = buf[1:2].fill_(torch.nan)
        rstd = torch.full((3, 32), -112.)
        rstd[1].fill_(torch.nan)
        inputs = [torch.zeros(64, dtype=torch.uint8), torch.zeros(64, dtype=torch.uint8), x, w, z]
        before = [t.clone() for t in inputs]
        tensors = [*inputs[:3], y, w, z] + ([rstd[1]] if stats else [])
        desc = [MemRef(t.data_ptr(), t.data_ptr(), 0, t.numel(), 1) for t in tensors]
        fn(*(ct.byref(d) for d in desc), 128, 128, 128, 4096, 32, 128, 1e-6, 1, 1, 1, 0, 0, 0)
        assert all(torch.equal(t, b) for t, b in zip(inputs, before))
        assert (buf[[0, 2]] == -111.).all() and y.isfinite().all()
        assert (rstd[[0, 2]] == -112.).all()
        if stats:
            torch.testing.assert_close(rstd[1], torch.rsqrt(x.float().square().mean(-1)[0] + 1.e-6),
                                       rtol=3e-6, atol=3e-6)
        return y

    return call, dict(input_sha256=sha256(source.encode()).hexdigest(),
                      digests={p.name: sha256(p.read_bytes()).hexdigest() for p in (mlir, llvm, ir, lib)})
