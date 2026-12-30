# SPDX-License-Identifier: Apache-2.0
"""Link just the floating-point CPU torch.ops against the two verified handlers."""
import json
from pathlib import Path
import sys
import sysconfig

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import build_retain as retain

base = retain.base


def stage(root, vllm):
    cpu = vllm / "csrc/cpu"
    types = (cpu / ("cpu_types_arm.hpp" if retain.ARM else "cpu_types_x86.hpp")).read_text()
    kernels = (cpu / "dnnl_kernels.cpp").read_text()
    bindings = (cpu / "torch_bindings.cpp").read_text()
    # Keep the floating-point dispatcher macros, both native functions and
    # their real registration statements. Omit the unrelated int8 kernels.
    source = """// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include <torch/types.h>
#include <torch/library.h>
#include <ATen/Dispatch.h>
#include "core/registration.h"
#include "cpu/dnnl_helper.h"
"""
    source += types[types.index("#define VLLM_DISPATCH_CASE_FLOATING_TYPES("):
                    types.index("#define FORCE_INLINE")]
    source += bindings[bindings.index("#undef TORCH_EXTENSION_NAME"):
                       bindings.index("int64_t create_onednn_scaled_mm_handler(")]
    source += "bool is_onednn_acl_supported();\n"
    source += kernels[kernels.index("int64_t create_onednn_mm_handler("):] + "\n"
    opening = "TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, ops) {"
    assert bindings.count(opening) == 1
    start = bindings.rindex("#if ", 0, bindings.index("// Helper function to release oneDNN"))
    source += opening + "\n" + bindings[start:bindings.index("// Create oneDNN W8A8 handler")]
    source += "\n#endif\n}\n"
    target = root / "ops.cpp"
    target.write_text(source)
    return target


def main(root, folder):
    retain.main(root)
    vllm = root / "vllm"
    pair = json.loads((root / "pair.json").read_text())
    assert pair["sources"]["vllm-project/vllm"] == base.VLLM
    source = stage(root, vllm)
    cpu = root / "weights/csrc"
    onednn = root / "oneDNN"
    build = root / "dnnl-build"
    archive, = build.rglob("libdnnl.a")
    torch_root = Path(torch.__file__).resolve().parent
    lib = torch_root / "lib"
    omp = base.libgomp(torch_root)
    extra = [lib / "libarm_compute.so"] if retain.ARM else []
    flags = ["g++", "-std=c++20", "-O2", "-DNDEBUG", "-fPIC", "-fopenmp",
             "-fvisibility=hidden", "-fvisibility-inlines-hidden", "-DVLLM_CPU_EXTENSION",
             f"-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}",
             *pair["common_flags"], *([] if retain.ARM else ["-mavx2"]),
             "-I", cpu, "-I", vllm / "csrc", "-I", onednn / "include",
             "-I", build / "include", "-I", onednn / "src", "-I", onednn / "third_party",
             "-isystem", torch_root / "include", "-isystem", torch_root / "include/torch/csrc/api/include",
             "-isystem", sysconfig.get_path("include")]
    manifest = {"source": base.digest(source), "observer": base.digest(HERE / "inspect.cc")}
    for label in ("original", "candidate"):
        opt = [retain.OPT_IN] if label == "candidate" else []
        helper = root / f"{label}-dnnl_helper.o"
        scratch = root / "scratch.o"
        for path in (helper, scratch, archive, *extra):
            assert base.digest(path) == pair["sha256"][path.name]
        target = root / f"ops-{label}.so"
        # Each translation unit sees the same handler layout. No prepack_*
        # driver symbols are linked. Registration is isolated by subprocess.
        base.run(*flags, *opt, "-shared", "-Wl,-z,defs", "-Wl,--exclude-libs,ALL",
                 source, HERE / "inspect.cc", helper, scratch, archive,
                 *extra, lib / "libtorch.so", lib / "libtorch_cpu.so", lib / "libc10.so",
                 omp, "-lpthread", "-ldl", f"-Wl,-rpath,{lib}:{omp.parent}", "-o", target)
        manifest[label] = base.digest(target)
    (folder / "ops.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    assert __debug__
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
