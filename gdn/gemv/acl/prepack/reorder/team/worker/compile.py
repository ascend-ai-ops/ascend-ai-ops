# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Build the actual vLLM Arm extension twice, sharing all unchanged objects."""
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

import torch

HERE = Path(__file__).resolve().parent
TEAM, REORDER, PRE = HERE.parents[:3]
sys.path.insert(0, str(PRE))
from build import SOURCES, checkout, digest, run


def build(root, out, report):
    assert __debug__ and platform.machine() == "aarch64" and torch.__version__ == "2.14.0+cpu"
    caps = torch.cpu.get_capabilities()
    sve = caps.get("sve_max_length") if caps.get("sve") and caps.get("bf16") else None
    target = f"_C_SVE{sve}" if sve in (128, 256) else "_C"
    vllm = checkout(root, "vllm-project/vllm")
    dnnl = checkout(root, "uxlfoundation/oneDNN")
    acl = checkout(root, "ARM-software/ComputeLibrary")
    cmake = root / "cmake"
    out.mkdir(parents=True)
    for tree in (vllm, dnnl, acl):
        legal = out / "licenses" / tree.name
        legal.mkdir(parents=True)
        for f in tree.iterdir():
            if f.is_file() and f.name.upper().startswith(("LICENSE", "NOTICE", "COPYING")):
                shutil.copyfile(f, legal / f.name)
            elif f.is_dir() and f.name.upper() == "LICENSES":
                shutil.copytree(f, legal / f.name)
        assert any(f.is_file() for f in legal.rglob("*")), tree.name
    opt = vllm / "cmake/cpu_extension.cmake"
    source = opt.read_text()
    jobs = '--build build -- -j${NPROC}'
    assert source.count(jobs) == 1
    opt.write_text(source.replace(jobs, '--build build -- -j3'))
    os.environ.update(ACL_ROOT_DIR=str(acl), FETCHCONTENT_SOURCE_DIR_ONEDNN=str(dnnl))
    # The CPython executable and CMake entry point match the official CPU build.
    run("cmake", "-S", vllm, "-B", cmake, "-G", "Ninja", "-DVLLM_TARGET_DEVICE=cpu",
        f"-DVLLM_PYTHON_EXECUTABLE={sys.executable}", "-DCMAKE_BUILD_TYPE=Release",
        "-DCMAKE_CXX_COMPILER=g++", "-DFETCHCONTENT_FULLY_DISCONNECTED=ON",
        f"-DACL_LIB_DIR={acl / 'build'}")
    helper = vllm / "csrc/cpu/dnnl_helper.cpp"
    provenance = dict(arch=platform.machine(), torch=torch.__version__, sources=SOURCES, target=target,
                      sve=sve, cmake=digest(opt), compile=digest(HERE / "compile.py"), variants={})
    for name in ("original", "candidate"):
        if name == "candidate":
            run("git", "-C", vllm, "apply", "--whitespace=error", REORDER / "blocked.patch")
            shutil.copyfile(REORDER / "ArmBlockedReorder.h", helper.with_name("ArmBlockedReorder.h"))
            run("git", "-C", vllm, "apply", "--whitespace=error", TEAM / "team.patch")
            text = helper.read_text()
            anchor = '#if defined(VLLM_ARM_BF16_BLOCKED_REORDER)'
            assert text.count(anchor) == 1
            helper.write_text(text.replace(anchor, "#define VLLM_ARM_BF16_BLOCKED_REORDER 1\n"
                                          "#define VLLM_ARM_BF16_REORDER_TEAM 1\n" + anchor))
        modules = (target, "spinloop", "fs_io_C")
        run("cmake", "--build", cmake, "--parallel", "2", "--target", *modules)
        installed = out / name
        for mod in modules:
            run("cmake", "--install", cmake, "--component", mod, "--prefix", installed, "--strip")
        libraries = {f.name: digest(f) for f in (installed / "vllm").glob("*.so")}
        assert len(libraries) == 3 and all(any(k.startswith(m + ".") for k in libraries) for m in modules)
        obj, = cmake.rglob("dnnl_helper.cpp.o")
        provenance["variants"][name] = dict(libraries=libraries, source=digest(helper), object=digest(obj))
    left, right = provenance["variants"].values()
    assert left["object"] != right["object"]
    assert [k.split(".")[0] for k, v in left["libraries"].items()
            if v != right["libraries"][k]] == [target]
    result = json.dumps(provenance, indent=2) + "\n"
    (out / "build.json").write_text(result)
    (report / "build.json").write_text(result)
    print(result)


if __name__ == "__main__":
    build(*(Path(p).resolve() for p in sys.argv[1:]))
