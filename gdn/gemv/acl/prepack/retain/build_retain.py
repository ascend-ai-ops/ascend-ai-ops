# SPDX-License-Identifier: Apache-2.0
"""Compile both variants with their own class definition and one shared oneDNN build."""
import json
from pathlib import Path
import platform
import shutil
import sys

import torch

HERE = Path(__file__).resolve().parent
PRE = HERE.parent
sys.path.insert(0, str(PRE / "probe"))
import build_pair as pair

base = pair.base
ARCH = platform.machine()
ARM = ARCH == "aarch64"
FLAGS = ["-DVLLM_ARM_BF16_BLOCKED_REORDER=1"]
OPT_IN = "-DVLLM_ARM_BF16_RETAIN_PREFILL=1"
HEADER_SHA = "1c908b7faa8bf23bf9fb95f95b75a5854d6618eb64a980095b78874b37d24262"


def prepare(root, vllm):
    tree = root / "weights"
    cpu = tree / "csrc/cpu"
    cpu.mkdir(parents=True)
    base.run("git", "init", "-q", tree)
    for name, digest in (("dnnl_helper.cpp", pair.SOURCE_SHA), ("dnnl_helper.h", HEADER_SHA)):
        source = vllm / "csrc/cpu" / name
        pair.verify(source, digest)
        shutil.copyfile(source, cpu / name)
    for patch in (PRE / "reorder/blocked.patch", HERE / "retain.patch"):
        base.run("git", "-C", tree, "apply", "--whitespace=error", patch)
    for header in (PRE / "reorder/ArmBlockedReorder.h", HERE / "ArmPrefillSlot.h"):
        shutil.copyfile(header, cpu / header.name)
    # The same execution adapter on both hosts. The x86 build omits ACL, which
    # is the upstream guarded route, and cannot take the Arm-only branch.
    driver = (PRE / "probe/driver.cc").read_text()
    guard = '#if !defined(__aarch64__) || !defined(VLLM_USE_ACL)\n#error This adapter requires the AArch64 vLLM ACL path.\n#endif'
    assert driver.count(guard) == 1
    if not ARM:
        driver = driver.replace(guard, "")
    driver += """
API size_t prepack_reserved() noexcept {
#ifdef VLLM_ARM_PREFILL_SLOT_AVAILABLE
  return vllm_arm_prefill::Slot::live_bytes();
#else
  return 0;
#endif
}
"""
    (tree / "driver.cc").write_text(driver)
    return tree


def main(root):
    assert __debug__ and sys.platform == "linux" and ARCH in ("aarch64", "x86_64")
    assert torch.__version__ == "2.10.0+cpu" and base.VLLM == pair.VLLM
    root.mkdir(parents=True, exist_ok=True)
    assert not any(root.iterdir())
    torch_root = Path(torch.__file__).resolve().parent
    lib = torch_root / "lib"
    omp = base.libgomp(torch_root)
    abi = f"-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}"
    vllm = base.checkout(root, "vllm-project/vllm")
    source = prepare(root, vllm)
    scratch = base.scratchpad(root, vllm / "csrc/cpu")
    dnnl = base.checkout(root, "uxlfoundation/oneDNN")
    libraries, arch_flags = [], []
    refs = dict(base.SOURCES)
    if ARM:
        version = base.wheel_acl()
        assert version["version_matches"] and version["commit_matches"]
        acl = base.checkout(root, "ARM-software/ComputeLibrary")
        libraries.append(lib / "libarm_compute.so")
        build = base.configure_onednn(root, dnnl, acl, libraries[0], abi)
        arch_flags = ["-march=armv8.2-a+dotprod+fp16", "-DVLLM_USE_ACL"]
    else:
        version = None
        del refs["ARM-software/ComputeLibrary"]
        build = root / "dnnl-build"
        base.run("cmake", "-S", dnnl, "-B", build, "-G", "Ninja",
                 "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_POSITION_INDEPENDENT_CODE=ON",
                 "-DCMAKE_CXX_COMPILER=g++", f"-DCMAKE_CXX_FLAGS={abi}",
                 "-DFETCHCONTENT_FULLY_DISCONNECTED=ON",
                 "-DONEDNN_LIBRARY_TYPE=STATIC", "-DONEDNN_CPU_RUNTIME=OMP",
                 "-DONEDNN_BUILD_GRAPH=OFF", "-DONEDNN_BUILD_DOC=OFF",
                 "-DONEDNN_BUILD_EXAMPLES=OFF", "-DONEDNN_BUILD_TESTS=OFF",
                 "-DONEDNN_ENABLE_WORKLOAD=INFERENCE", "-DONEDNN_ENABLE_PRIMITIVE=MATMUL;REORDER",
                 "-DONEDNN_VERBOSE=ON")

    flags = ["g++", "-std=c++20", "-O3", "-DNDEBUG", "-fPIC", "-fopenmp", abi,
             "-fvisibility=hidden", "-fvisibility-inlines-hidden", "-DVLLM_CPU_EXTENSION",
             f'-DONEDNN_REV="{base.ONEDNN}"', *arch_flags, *FLAGS,
             "-I", root / "bridge", "-I", source / "csrc", "-I", dnnl / "include",
             "-I", build / "include", "-I", dnnl / "src", "-I", dnnl / "third_party",
             "-isystem", torch_root / "include", "-include", "sstream",
             "-include", "unordered_map", "-include", "memory"]
    objects = {}
    common = root / "scratch.o"
    base.run(*flags, "-c", scratch, "-o", common)
    for label in ("original", "candidate"):
        objects[label] = []
        opt = [OPT_IN] if label == "candidate" else []
        for unit in (source / pair.SOURCE, source / "driver.cc"):
            obj = root / f"{label}-{unit.stem}.o"
            base.run(*flags, *opt, "-c", unit, "-o", obj)
            objects[label].append(obj)
    for a, b in zip(objects["original"], objects["candidate"], strict=True):
        assert (base.digest(a) != base.digest(b)) == ARM
    base.run("cmake", "--build", build, "--target", "dnnl", "--parallel", "2")
    archive, = build.rglob("libdnnl.a")
    digests = {p.name: base.digest(p) for p in (
        *libraries, archive, common, source / "driver.cc", source / pair.SOURCE,
        (source / pair.SOURCE).with_suffix(".h"), PRE / "reorder/blocked.patch",
        PRE / "reorder/ArmBlockedReorder.h", HERE / "retain.patch", HERE / "ArmPrefillSlot.h")}
    for label, group in objects.items():
        target = root / f"lib{label}.so"
        base.run("g++", "-shared", "-Wl,-z,defs", "-Wl,--exclude-libs,ALL",
                 *group, common, archive, *libraries, lib / "libc10.so", omp, "-lpthread", "-ldl",
                 f"-Wl,-rpath,{lib}:{omp.parent}", "-o", target)
        digests.update({p.name: base.digest(p) for p in [*group, target]})
        base.run(sys.executable, PRE / "probe/build_pair.py", "--check", target, digests[target.name])
    info = dict(arch=ARCH, torch=torch.__version__, sources=refs, acl=version, openmp=omp.name,
                common_flags=FLAGS + arch_flags, candidate_flag=OPT_IN, sha256=digests)
    (root / "pair.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
