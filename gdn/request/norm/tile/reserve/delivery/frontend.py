# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Generate both pinned kernel sources without compiling or executing them on a device."""
import argparse
from hashlib import sha256
import importlib.util
from pathlib import Path
import sys

from verify import KIT, verify


def lower(kernel, tokens, reserve=False):
    import tilelang

    fn = kernel.build(tokens)
    if reserve:
        fn = fn.with_attr("tl.gdn_norm_16x128_ub", 1)
    with tilelang.tvm.transform.PassContext(opt_level=3, config=kernel.PASS_CONFIGS):
        return tilelang.lower(fn, target="ascendc", platform="A2",
                              enable_device_compile=False, enable_host_codegen=False)


def main(tl, reserve):
    doc = verify(tl, "patched")
    from tilelang.env import TILELANG_TEMPLATE_PATH

    if Path(TILELANG_TEMPLATE_PATH).resolve() != (tl / "src").resolve():
        raise RuntimeError("set TL_TEMPLATE_PATH to the patched source tree's src before importing TileLang")
    spec = importlib.util.spec_from_file_location("tl_gdn_norm_example", KIT / doc["kernel"]["tuned"])
    kernel = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = kernel
    spec.loader.exec_module(kernel)
    for label, tokens in (("prefill", 64), ("decode", 1)):
        artifact = lower(kernel, tokens, reserve)
        code = artifact.kernel_source
        digest = sha256(code.encode()).hexdigest()
        record = doc["generated"][label]["enabled" if reserve else "disabled"]
        if digest != record["sha256"] or code.count(f"pipe.InitBuffer(ascend_ub, {record['bytes']});") != 1:
            raise RuntimeError(f"{label} differs from archived code, observed SHA-256 {digest}")
        print(label, record["bytes"], digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tl", type=Path, help="patched TileLang-Ascend checkout")
    parser.add_argument("--reserve", action="store_true", help="opt into the compact A2 UB allocation")
    args = parser.parse_args()
    main(args.tl, args.reserve)
