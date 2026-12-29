"""Check a broadcast rewrite against the archived 79 readouts. CPU only."""
import ctypes as ct
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "native"), str(HERE.parent)]
from adapter import ARCH, MemRef, ENTRY, PASSES, I32, I64, host, EVIDENCE
from project import consume, digest, weights


def build(root):
    prefix = Path("/usr/lib/llvm-19")
    include = root / "ascend/include/TritonToLinalg"
    include.mkdir(parents=True)
    shutil.copyfile(HERE / "GdnBroadcast.h", include / "GdnBroadcast.h")
    driver = root / "driver"
    subprocess.run(["clang++-19", "-std=c++17", "-I", root, "-I", prefix / "include", HERE / "driver.cc",
                    "-L", prefix / "lib", f"-Wl,-rpath,{prefix}/lib", "-lMLIR", "-lLLVM", "-o", driver], check=True)
    return driver


def transform(tmp, folder, driver, n):
    src = EVIDENCE / f"candidate{n}.mlir"
    record = json.loads((EVIDENCE / ARCH / "lower.json").read_text())["variants"][src.stem]
    fmt = json.loads((EVIDENCE / "source-format.json").read_text())[src.name]
    assert sha256(src.read_bytes()).hexdigest() == fmt["stored_sha256"]
    assert record["adapter_sha256"] == fmt["raw_sha256"]
    def call(target, mode):
        return subprocess.check_output([driver, src, target, mode])
    before = call("off", "keep")
    assert before == call("Ascend910B1", "keep")
    after = call("Ascend910B2", "merge")
    assert before.count(b"linalg.broadcast") == 2 and b"linalg.generic" not in before
    assert after.count(b"linalg.generic") == 1 and b"linalg.broadcast" not in after
    for op in (b"arith.mulf", b"linalg.reduce", b"math.exp", b"arith.truncf",
               b"bufferization.materialize_in_destination", b"memref.copy"):
        assert before.count(op) == after.count(op) > 0
    (folder / f"fold{n}.mlir").write_bytes(after)
    return before.decode(), after.decode()


def compile_one(tmp, name, source):
    base = tmp / name
    # Preserve all affine map aliases from the generic printer. Remove device metadata only.
    maps, sep, text = source.partition("module attributes")
    assert sep and all(not x.strip() or x.startswith("#") for x in maps.splitlines())
    body = maps + host(sep + text, False)
    mlir, ll, lib = [base.with_suffix(ext) for ext in (".mlir", ".ll", ".so")]
    mlir.write_text(body)
    stages = [str("--" + item) for item in PASSES]
    loops = base.with_suffix(".loops.mlir")
    i = stages.index("--convert-linalg-to-loops") + 1
    subprocess.run(["mlir-opt-19", mlir, *stages[:i], "-o", loops], check=True)
    code = subprocess.check_output(["mlir-opt-19", loops, *stages[i:]])
    subprocess.run(["mlir-translate-19", "--mlir-to-llvmir", "-o", ll], input=code, check=True)
    subprocess.run(["clang-19", "-O2", "-fPIC", "-shared", "-ffp-contract=off", "-rtlib=compiler-rt",
                    "-Wl,-Bsymbolic,-z,defs", ll, "-L/usr/lib/llvm-19/lib", "-Wl,-rpath,/usr/lib/llvm-19/lib",
                    "-lmlir_c_runner_utils", "-lm", "-o", lib], check=True)
    fn = getattr(ct.CDLL(str(lib)), "_mlir_ciface_" + ENTRY)
    fn.argtypes = [ct.POINTER(MemRef)] * 6 + [I64]*4 + [I32, I32, ct.c_float] + [I32]*6
    fn.restype = None
    summary = dict(sha256=sha256(source.encode()).hexdigest(),
                   host_ir=sha256(body.encode()).hexdigest(), llvm=sha256(ll.read_bytes()).hexdigest(),
                   loops=loops.read_text().count("scf.for "), stack=loops.read_text().count("memref.alloca("))
    print(name, summary, flush=True)
    return fn, summary


class Layer:
    def __init__(self, call):
        self.call = call

    def forward_oot(self, x, z, out):
        n = len(x)
        assert x.is_contiguous() and out.is_contiguous() and z.stride()[1:] == (128, 1)
        pitch = 4096 if n == 1 else 12288
        blocks = 1 if n == 1 else 32
        buffers = [torch.zeros(64, dtype=torch.uint8), torch.zeros(64, dtype=torch.uint8),
                   x, out, weights()[0], z]
        desc = [MemRef(t.data_ptr(), t.data_ptr(), 0, t.numel(), 1) for t in buffers]
        desc[-1].size = (n-1)*pitch + 4096
        for pid in range(blocks):
            self.call(*(ct.byref(d) for d in desc), 128, 128, 128, pitch, 32*n, 128, 1.e-6,
                      blocks, 1, 1, pid, 0, 0)
        assert all(not t.count_nonzero() for t in buffers[:2])
        return out


@torch.no_grad()
def run(folder, tmp):
    assert __debug__
    torch.set_num_threads(1)
    driver = build(tmp)
    compiled, kernels = {}, {}
    for n in (1, 64):
        kernels[n] = []
        for label, module in zip(("before", "fold"), transform(tmp, folder, driver, n)):
            name = label + str(n)
            call, compiled[name] = compile_one(tmp, name, module)
            kernels[n].append(Layer(call))
    original = json.loads((EVIDENCE / ARCH / "tile-consumer.json").read_text())["steps"]
    steps = []
    for previous in original:
        i, n = previous["offset"], previous["tokens"]
        src = Path("inputs") / f"gdn-readouts-{ARCH}" / f"x-{i}.bf16"
        x = torch.frombuffer(bytearray(src.read_bytes()), dtype=torch.bfloat16).view(n, 32, 128)
        assert digest(x) == previous["x"]
        a, b = [consume(x, i, layer, "rne")[1] for layer in kernels[n]]
        assert a == b
        a["same_as_archived_tile_norm"] = a["norm"] == previous["norm"]
        steps.append(a)
    assert len(steps) == 16
    report = dict(arch=ARCH, compiled=compiled, passes=PASSES, steps=steps,
                  device_compile=False, hfusion_legalization_verified=False)
    (folder / "fold.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(sys.argv[1]), Path(tmp))
