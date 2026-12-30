# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Generate and check both A2 kernels without compiling or launching device code."""
import argparse
from hashlib import sha256
import importlib.util
from pathlib import Path
import sys

from kit import HEADER, KIT, verify


def lower(kernel, tokens, vector=False):
    import tilelang

    fn = kernel.build(tokens)
    fn = fn.with_attr("tl.gdn_norm_16x128_ub", 1)
    if vector:
        fn = fn.with_attr("tl.gdn_norm_16x128_vector", 1)
    with tilelang.tvm.transform.PassContext(opt_level=3, config=kernel.PASS_CONFIGS):
        return tilelang.lower(fn, target="ascendc", platform="A2",
                              enable_device_compile=False, enable_host_codegen=False)


def main(tl, vector):
    stage = "vector" if vector or (tl / HEADER).exists() else "reserve"
    doc = verify(tl, stage)
    from tilelang.env import TILELANG_TEMPLATE_PATH

    if Path(TILELANG_TEMPLATE_PATH).resolve() != (tl / "src").resolve():
        raise RuntimeError("set TL_TEMPLATE_PATH to this source tree's src before importing TileLang")
    spec = importlib.util.spec_from_file_location("tl_gdn_norm_example", KIT / doc["kernel"]["tuned"])
    kernel = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = kernel
    spec.loader.exec_module(kernel)
    mode = "vector" if vector else "mixed"
    for label, tokens in (("prefill", 64), ("decode", 1)):
        artifact = lower(kernel, tokens, vector)
        code = artifact.kernel_source
        digest = sha256(code.encode()).hexdigest()
        item = doc["generated"][label][mode]
        if (digest != item["sha256"] or code.count("pipe.InitBuffer(ascend_ub, 58304);") != 1
                or code.count(f"main_kernel<<<{item['blocks']}, nullptr, stream>>>") != 1):
            raise RuntimeError(f"unexpected {mode} {label} source, observed SHA-256 {digest}")
        print(label, mode, item["blocks"], digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tl", type=Path)
    parser.add_argument("--vector", action="store_true", help="opt into the A2 vector-only launch")
    args = parser.parse_args()
    main(args.tl, args.vector)
