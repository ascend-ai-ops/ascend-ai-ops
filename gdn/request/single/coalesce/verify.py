"""Check the backend patch, then execute its result on both hosted CPU targets."""
import ast
import hashlib
import json
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import native

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parent / "evidence"
TRITON = json.loads((HERE.parents[2] / "sources.json").read_text())["triton"]
PREFIX = Path("/usr/lib/llvm-19")
ARCH = platform.machine()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def build(root):
    compiler = "third_party/ascend/backend/compiler.py"
    binding = "third_party/ascend/triton_ascend.cc"
    for rel in (compiler, binding):
        src = root / rel
        src.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/{TRITON['repo']}/{TRITON['rev']}/{rel}"
        data = subprocess.check_output(["curl", "-fsSL", "--max-time", "45", "--retry", "3", url])
        if rel == compiler:
            assert sha(data) == TRITON["sha256"][rel]
        else:
            blob = f"blob {len(data)}\0".encode() + data
            assert hashlib.sha1(blob).hexdigest() == "f5b032e24aab866931a8bb9201e744abda8a544f"
        src.write_bytes(data)
    subprocess.run(["git", "apply", "--whitespace=error", HERE / "backend.patch"], cwd=root, check=True)
    folder = root / "third_party/ascend/include/TritonToLinalg"
    folder.mkdir(parents=True)
    shutil.copyfile(HERE / "SingleDecodeStores.h", folder / "SingleDecodeStores.h")
    tree = ast.parse((root / compiler).read_text())
    cls, = [c for c in tree.body if getattr(c, "name", None) == "NPUOptions"]
    name = "enable_single_decode_stores"
    flag, = [a for a in cls.body if isinstance(a, ast.AnnAssign) and a.target.id == name]
    assert {k.arg: ast.literal_eval(k.value) for k in flag.value.keywords} == dict(default=False, kw_only=True)
    init, = [f for f in cls.body if getattr(f, "name", None) == "__post_init__"]
    guard = compile(ast.Module(body=init.body[:1], type_ignores=[]), compiler, "exec")
    for value in (True, False, "True", 1):
        try:
            exec(guard, dict(self=SimpleNamespace(**{name: value})))
        except TypeError as exc:
            assert name in str(exc) and type(value) is not bool
        else:
            assert type(value) is bool
    exe = root / "rewrite"
    subprocess.run(["clang++-19", "-std=c++17", "-I", root / "third_party",
                    "-I", PREFIX / "include", HERE / "driver.cc", "-L", PREFIX / "lib",
                    f"-Wl,-rpath,{PREFIX}/lib", "-lMLIR", "-lLLVM", "-o", exe], check=True)
    return exe


def main(out):
    assert __debug__
    src = EVIDENCE / "single.mlir"
    assert sha(src.read_bytes()) == json.loads((EVIDENCE / ARCH / "lower.json").read_text())["adapter_sha256"]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        exe = build(root)

        def run(path, arch, mode="keep"):
            return subprocess.check_output([exe, path, arch, mode])

        base = run(src, "off")
        assert run(src, "Ascend910B1") == base
        # Break only the last chain. Neither of the first two may then change.
        interrupted = root / "interrupted.mlir"
        needle = "    %reinterpret_cast_14 = memref.reinterpret_cast %arg10"
        text = src.read_text()
        assert text.count(needle) == 1
        interrupted.write_text(text.replace(needle, "    %barrier = memref.load %arg10[%c0] : memref<?xi32>\n" + needle))
        assert run(interrupted, "Ascend910B2") == run(interrupted, "off")
        transformed = run(src, "Ascend910B2", "merge")
        target = out / "coalesced.mlir"
        target.write_bytes(transformed)
        counts = {}
        for label, data in (("original", base), ("coalesced", transformed)):
            widths = [int(n) for n in re.findall(
                rb"bufferization\.materialize_in_destination [^\n]+\(tensor<(\d+)xi\d+>", data)]
            print(label, widths, flush=True)
            assert sum(widths) == 17 and data.count(b"memref.load") == 4 and data.count(b"scf.if") == 1
            assert widths == ([1] * 17 if label == "original" else [1, 4, 1, 6, 2, 1, 1, 1])
            counts[label] = widths
        work = root / "native"
        work.mkdir()
        checked = native.check(work, src.resolve(), target.resolve())
        record = dict(arch=ARCH, triton=TRITON["rev"], input_sha256=sha(src.read_bytes()),
                      output_sha256=sha(transformed), widths=counts, native=checked,
                      pass_unchanged=["off", "Ascend910B1", "interrupted"], device_compiled=False)
        (out / "coalesce.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
