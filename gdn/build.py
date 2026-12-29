"""Prepare the pinned release in a fresh runner directory, outside any checkout."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SOURCES = json.loads((HERE / "sources.json").read_text())
ARM_FLAGS = ["-march=armv8.2-a", "-mtune=tsv110"] if platform.machine() == "aarch64" else []


def fetch(root, name):
    source = SOURCES[name]
    base = f"https://raw.githubusercontent.com/{source['repo']}/{source['rev']}/"

    def download(item):
        path, digest = item
        data = subprocess.check_output(["curl", "-fsSL", "--max-time", "45", "--retry", "3", base + path])
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"unrecognized {name}/{path}")
        target = root / name / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(download, source["sha256"].items()))


def build(root, *, lookup=False, dtype=False, capability=False):
    src = root / "triton"
    backend = src / "third_party/ascend/backend"
    launcher = backend / "launcher_src"
    # Apply the two release hunks needed by the upstream Ascend hot JIT.
    subprocess.run(["git", "apply", "--include=python/triton/runtime/jit.py",
                    "--include=python/triton/_utils.py", "third_party/ascend/patch/triton-ascend-3.6.0.patch"],
                   cwd=src, check=True)
    shutil.copy(backend / "block_batching.py", backend / "baseline.py")
    subprocess.run(["git", "apply", HERE / "triton-prefix.patch"], cwd=src, check=True)
    if lookup or dtype or capability:
        shutil.copy(backend / "block_batching.py", backend / "prefix.py")
        mode = "capability" if capability else "dtype" if dtype else "lookup"
        patch = f"triton-{mode}.patch"
        subprocess.run(["git", "apply", HERE / "bridge" / patch], cwd=src, check=True)
    # The rest of this translation unit links to CANN. Use the release's
    # conversion functions verbatim with its own argument layout headers.
    runtime = (launcher / "launcher_runtime.cpp").read_text()
    start = runtime.index("// These CPython numeric conversion APIs")
    end = runtime.index("std::vector<int64_t> tensorShape(", start)
    (launcher / "convert.inc").write_text(runtime[start:end])
    includes = subprocess.check_output([sys.executable, "-m", "pybind11", "--includes"], text=True).split()
    subprocess.run(["g++", "-std=c++17", "-O3", "-shared", "-fPIC", "-fvisibility=hidden",
                    *ARM_FLAGS, *includes, "-I", src / "python/src", "-I", launcher,
                    HERE / "launcher.cc", "-o", root / "_gdn_native.so"], check=True)


if __name__ == "__main__":
    work = Path(sys.argv[1]).resolve()
    work.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[2:] or SOURCES:
        fetch(work, name)
        if name == "triton":
            build(work)
