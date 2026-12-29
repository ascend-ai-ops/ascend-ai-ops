"""Build two isolated vLLM handlers against one pinned oneDNN archive."""
import ctypes
import json
from pathlib import Path
import shutil
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import build as base

PATCH = HERE / "probe.patch"
FLAG = "-DVLLM_ARM_BF16_DECODE_PROBE=1"
SOURCE = Path("csrc/cpu/dnnl_helper.cpp")
VLLM = "82b186332050086d6d5abc711168eef352d83d9a"
SOURCE_SHA = "f8fe9d9d7dc3b1537aa05ee582ace40b4a0b0b25720b7cb97f8b7a0a0fec0525"


def verify(path, sha256):
    if base.digest(path) != sha256:
        raise RuntimeError(f"SHA-256 mismatch for {path.name}")


def check_exports(path, sha256):
    # Fresh interpreter, torch loaded first as in the consumer. No matmuls.
    verify(path, sha256)
    lib = ctypes.CDLL(str(path))
    for name in ("create", "run", "rows", "storage", "bytes", "is_nd", "destroy", "error"):
        getattr(lib, "prepack_" + name)


def patched_copy(root, original):
    # Keep the original checkout and its objects intact.
    tree = root / "probe-source"
    candidate = tree / SOURCE
    candidate.parent.mkdir(parents=True)
    shutil.copyfile(original, candidate)
    base.run("git", "init", "-q", tree)
    base.run("git", "-C", tree, "apply", "--check", PATCH)
    base.run("git", "-C", tree, "apply", "--whitespace=error", PATCH)
    # There is a separate kProbeM in the quantized handler. Only the second
    # declaration may change. This also protects execute() and its caches.
    raw = original.read_bytes()
    prefix, decl, suffix = raw.rpartition(b"  constexpr dnnl_dim_t kProbeM = 128;")
    after = candidate.read_bytes()
    if not (decl and after != raw and after.startswith(prefix) and after.endswith(suffix)):
        raise RuntimeError("unexpected edit outside the floating-point probe")
    return candidate


def main(root):
    if base.VLLM != VLLM:
        raise RuntimeError("probe.patch requires the pinned vLLM source")
    # The outer build checks the wheel ACL revision, builds the stock adapter,
    # and is the only invocation of the oneDNN build in this job.
    base.main(root)
    manifest = json.loads((root / "build.json").read_text())
    vllm = root / "vllm"
    dnnl, build = root / "oneDNN", root / "dnnl-build"
    archive, = build.rglob("libdnnl.a")
    torch_root = Path(torch.__file__).resolve().parent
    lib = torch_root / "lib"
    acl = lib / "libarm_compute.so"
    omp = base.libgomp(torch_root)
    original = vllm / SOURCE
    verify(original, SOURCE_SHA)
    for path in (original, original.with_suffix(".h"), archive, acl, root / "libprepack.so"):
        verify(path, manifest["sha256"][path.name])
    candidate = patched_copy(root, original)

    flags = ["g++", "-std=c++20", "-O3", "-DNDEBUG", "-fPIC", "-fopenmp",
             "-fvisibility=hidden", "-fvisibility-inlines-hidden",
             f"-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}",
             "-march=armv8.2-a+dotprod+fp16", "-DVLLM_USE_ACL", "-DVLLM_CPU_EXTENSION",
             f'-DONEDNN_REV="{base.ONEDNN}"', "-I", root / "bridge", "-I", vllm / "csrc",
             "-I", dnnl / "include", "-I", build / "include", "-I", dnnl / "src",
             "-I", dnnl / "third_party", "-isystem", torch_root / "include",
             "-include", "sstream", "-include", "unordered_map", "-include", "memory"]
    driver = root / "probe-driver.o"
    scratch = root / "scratch.o"
    base.run(*flags, "-c", HERE / "driver.cc", "-o", driver)
    digests = {p.name: base.digest(p) for p in
               (PATCH, HERE / "driver.cc", driver, scratch, archive, acl, original)}
    digests["candidate.cpp"] = base.digest(candidate)
    for name, source, extra in (("original", original, []), ("candidate", candidate, [FLAG])):
        obj = root / f"{name}.o"
        target = root / f"lib{name}.so"
        base.run(*flags, *extra, "-c", source, "-o", obj)
        for shared in (driver, scratch, archive, acl):
            verify(shared, digests[shared.name])
        base.run("g++", "-shared", "-Wl,-z,defs", "-Wl,--exclude-libs,ALL",
                 obj, scratch, driver, archive, acl, lib / "libc10.so", omp, "-lpthread", "-ldl",
                 f"-Wl,-rpath,{lib}:{omp.parent}", "-o", target)
        digests[obj.name] = base.digest(obj)
        digests[target.name] = base.digest(target)
        base.run(sys.executable, HERE / "build_pair.py", "--check", target, digests[target.name])
    if digests["liboriginal.so"] == digests["libcandidate.so"]:
        raise RuntimeError("identical probe libraries")
    pair = dict(arch=manifest["arch"], sources=manifest["sources"], torch=manifest["torch"],
                acl=manifest["acl"], candidate_flag=FLAG, isolated_loads=True, sha256=digests)
    (root / "pair.json").write_text(json.dumps(pair, indent=2) + "\n")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--check":
        check_exports(Path(sys.argv[2]), sys.argv[3])
    elif len(sys.argv) == 2:
        main(Path(sys.argv[1]).resolve())
    else:
        raise SystemExit("usage: build_pair.py EMPTY_BUILD_DIR")
