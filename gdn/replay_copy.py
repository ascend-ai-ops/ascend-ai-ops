"""Replay TileLang-Ascend GM->UB descriptors on a GitHub-hosted CPU.

Needs Python 3, git apply and g++ with C++17. The checkout stays untouched.
"""

import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile


REVISION = "d1c87a487f6075b1299dcbc7c4864b23ef76630e"
SHA256 = "0bb85334d59b6ab80217c5d5628b7344425448ae38a2404d1dd853be6d4068f2"
HEADER = Path("src/tl_templates/ascend/common.h")
HERE = Path(__file__).resolve().parent


def extract(source):
    # Include upstream element packing, Duplicate support, limit and full MTE2
    # function. Boundaries are pinned to this header, never a regex rewrite.
    helpers = source[source.index("template <typename T>\nconstexpr bool IsDuplicateSupported_v"):
                     source.index("CATLASS_DEVICE void disable_dma_atomic_compat()")]
    copy = source[source.index("constexpr uint32_t MAX_DMA_ROWS"):
                  source.index("template <typename T, uint32_t srcN, uint32_t srcM = 1>\n"
                               "CATLASS_DEVICE void\ncopy_ub_to_gm")]
    return helpers + copy


def main(root, output):
    original = (root / HEADER).read_bytes()
    if hashlib.sha256(original).hexdigest() != SHA256:
        raise ValueError(f"Expected tile-ai/tilelang-ascend {REVISION} common.h")
    with tempfile.TemporaryDirectory() as tmp:
        build = Path(tmp)
        target = build / HEADER
        target.parent.mkdir(parents=True)
        target.write_bytes(original)
        subprocess.run(["git", "apply", HERE / "tilelang-copy.patch"], cwd=build, check=True)
        for variant, source in (("before", original.decode()), ("after", target.read_text())):
            (build / f"{variant}.inc").write_text(extract(source))
        exe = build / "replay"
        subprocess.run(["g++", "-std=c++17", "-O2", "-I", build, HERE / "copy.cpp",
                        "-o", exe], check=True)
        lines = subprocess.check_output([exe], text=True).splitlines()
    report = dict(revision=REVISION, source_sha256=SHA256, architecture=platform.machine(),
                  cases=[json.loads(line) for line in lines])
    output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
