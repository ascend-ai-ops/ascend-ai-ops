"""Build the pinned vLLM CPU handler and its own oneDNN on GitHub Arm."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from check import ACL_COMMIT, wheel_acl
from fixture import VLLM

ONEDNN = "9c5be1cc59e368aebf0909e6cf20f981ea61462a"
SOURCES = {
    "vllm-project/vllm": VLLM,
    "uxlfoundation/oneDNN": ONEDNN,
    "ARM-software/ComputeLibrary": ACL_COMMIT,
}


def run(*args, **kwargs):
    subprocess.run(args, check=True, **kwargs)


def checkout(root, repo):
    # No redirects, user-configured URL rewrites, checkout filters or submodules.
    sha = SOURCES[repo]
    path = root / repo.split("/")[1]
    env = dict(os.environ, GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull,
               GIT_TERMINAL_PROMPT="0", GIT_LFS_SKIP_SMUDGE="1", GIT_ALLOW_PROTOCOL="https")
    run("git", "init", "-q", path, env=env)
    git = ["git", "-C", path, "-c", "http.followRedirects=false"]
    run(*git, "fetch", "--no-tags", "--depth=1", "--no-recurse-submodules",
        f"https://github.com/{repo}.git", sha, env=env)
    run(*git, "checkout", "-q", "--detach", "FETCH_HEAD", env=env)
    if subprocess.check_output([*git, "rev-parse", "HEAD"], env=env, text=True).strip() != sha:
        raise RuntimeError(f"unexpected revision for {repo}")
    return path


def scratchpad(root, cpu):
    # Keep the upstream class, implementation and TORCH_CHECK. The unrelated
    # get_available_l2_size() in the full header needs a later ATen API.
    directory = root / "bridge" / "cpu"
    directory.mkdir(parents=True)
    header = (cpu / "utils.hpp").read_text()
    source = (cpu / "utils.cpp").read_text()
    end = "}  // namespace cpu_utils"
    declaration = header[header.index("class ScratchPadManager {"):header.index(end)]
    body = source[source.index("namespace cpu_utils {"):source.index(end)]
    (directory / "utils.hpp").write_text(
        "#pragma once\n#include <cstdlib>\n#include <c10/util/Exception.h>\n"
        "namespace cpu_utils {\n" + declaration + end + "\n")
    implementation = directory / "scratch.cpp"
    implementation.write_text('#include "cpu/utils.hpp"\n' + body + end + "\n")
    return implementation


def configure_onednn(root, src, acl, library, abi):
    build = root / "dnnl-build"
    # FindACL normally searches for a separate ACL graph library. Neither the
    # primitives here nor this oneDNN build needs the optional graph component.
    run("cmake", "-S", src, "-B", build, "-G", "Ninja",
        "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_POSITION_INDEPENDENT_CODE=ON",
        "-DCMAKE_CXX_COMPILER=g++", f"-DCMAKE_CXX_FLAGS={abi}",
        "-DFETCHCONTENT_FULLY_DISCONNECTED=ON",
        "-DONEDNN_AARCH64_USE_ACL=ON", f"-DACL_INCLUDE_DIR:PATH={acl}",
        f"-DACL_EXTRA_INCLUDE_DIR:PATH={acl / 'include'}",
        f"-DACL_LIBRARY:FILEPATH={library}", "-DACL_GRAPH_LIBRARY:FILEPATH=",
        "-DONEDNN_LIBRARY_TYPE=STATIC", "-DONEDNN_CPU_RUNTIME=OMP",
        "-DONEDNN_BUILD_GRAPH=OFF", "-DONEDNN_BUILD_DOC=OFF",
        "-DONEDNN_BUILD_EXAMPLES=OFF", "-DONEDNN_BUILD_TESTS=OFF",
        "-DONEDNN_ENABLE_WORKLOAD=INFERENCE", "-DONEDNN_ENABLE_PRIMITIVE=MATMUL;REORDER",
        "-DONEDNN_ENABLE_JIT_PROFILING=ON", "-DONEDNN_ENABLE_ITT_TASKS=ON",
        "-DONEDNN_ENABLE_MAX_CPU_ISA=ON", "-DONEDNN_ENABLE_CPU_ISA_HINTS=ON",
        "-DONEDNN_VERBOSE=ON")
    cache = (build / "CMakeCache.txt").read_text().splitlines()
    if "DNNL_AARCH64_USE_ACL:BOOL=ON" not in cache:
        raise RuntimeError("oneDNN ACL backend not configured")
    return build


def libgomp(torch_root):
    # Like vLLM, prefer PyTorch's OpenMP runtime over a second copy.
    dirs = (torch_root / "lib", torch_root.parent / "torch.libs")
    bundled = {p.resolve() for directory in dirs for p in directory.glob("libgomp*.so*")}
    if bundled:
        library, = bundled
        return library
    path = subprocess.check_output(["g++", "-print-file-name=libgomp.so"], text=True)
    return Path(path.strip()).resolve(strict=True)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main(root):
    if sys.platform != "linux" or platform.machine() != "aarch64":
        raise RuntimeError("requires Linux aarch64")
    version = wheel_acl()
    if (torch.__version__ != "2.10.0+cpu" or not version["version_matches"]
            or not version["commit_matches"]):
        raise RuntimeError(f"unexpected torch/ACL combination: {torch.__version__}, {version}")
    torch_root = Path(torch.__file__).resolve().parent
    lib = torch_root / "lib"
    acl_lib = lib / "libarm_compute.so"
    omp = libgomp(torch_root)
    abi = f"-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}"
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise RuntimeError(f"expected an empty build directory: {root}")
    vllm = checkout(root, "vllm-project/vllm")
    dnnl = checkout(root, "uxlfoundation/oneDNN")
    acl = checkout(root, "ARM-software/ComputeLibrary")
    cpu = vllm / "csrc" / "cpu"
    scratch = scratchpad(root, cpu)
    build = configure_onednn(root, dnnl, acl, acl_lib, abi)

    # The pinned headers (including oneDNN internals) must precede torch/include,
    # which ships a different oneDNN. Build the unedited handler as its own TU.
    objects = []
    for source in [cpu / "dnnl_helper.cpp", scratch, HERE / "driver.cc"]:
        obj = root / (source.stem + ".o")
        run("g++", "-std=c++20", "-O3", "-DNDEBUG", "-fPIC", "-fopenmp",
            "-fvisibility=hidden", "-fvisibility-inlines-hidden", abi,
            "-march=armv8.2-a+dotprod+fp16", "-DVLLM_USE_ACL", "-DVLLM_CPU_EXTENSION",
            f'-DONEDNN_REV="{ONEDNN}"', "-I", root / "bridge", "-I", vllm / "csrc",
            "-I", dnnl / "include", "-I", build / "include", "-I", dnnl / "src",
            "-I", dnnl / "third_party", "-isystem", torch_root / "include",
            "-include", "sstream", "-include", "unordered_map", "-include", "memory",
            "-c", source, "-o", obj)
        objects.append(obj)
    # Surface header/adapter incompatibilities before the expensive library build.
    run("cmake", "--build", build, "--target", "dnnl", "--parallel", "2")
    target = root / "libprepack.so"
    archive, = build.rglob("libdnnl.a")
    run("g++", "-shared", "-Wl,-z,defs", "-Wl,--exclude-libs,ALL",
        *objects, archive, acl_lib, lib / "libc10.so", omp, "-lpthread", "-ldl",
        f"-Wl,-rpath,{lib}:{omp.parent}", "-o", target)
    # Resolve dependencies now. The caller performs all computation separately.
    ctypes.CDLL(str(target))
    manifest = dict(arch=platform.machine(), torch=torch.__version__, sources=SOURCES,
                    acl=version, acl_link="torch wheel shared", openmp=omp.name,
                    onednn_link="static", parallel=2,
                    sha256={p.name: digest(p) for p in
                            (cpu / "dnnl_helper.cpp", cpu / "dnnl_helper.h", acl_lib,
                             HERE / "driver.cc", archive, target)})
    (root / "build.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(target, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
