# SPDX-License-Identifier: MIT
"""Compare both reservations through the same archived readouts and projection."""
from collections import Counter
import ctypes as ct
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from unittest.mock import patch

import torch

from prepare import ARCHIVE, BLOB, HERE, SCRATCH, SOURCE, bridge, emit, generate, stage

sys.path.insert(0, str(SCRATCH.parents[1]))
from project import consume, digest, weights


class Norm:
    def __init__(self, fn):
        self.fn = fn
        self.totals = Counter()

    def forward_oot(self, x, z, out):
        self.traffic = self.fn(x, z, weights()[0], out)
        self.totals.update(self.traffic)
        return out


def compiler(folder, generated):
    def compile_body(source_dir, tmp, name, tokens, item):
        source = folder / f"{name}.cc"
        assert emit.sha(source) == generated[name]["sha256"]
        assert generated[name]["baseline_sha256"] == item["sha256"]
        assert emit.sha(source_dir / source.name) == item["sha256"] and tokens == item["tokens"]
        code = source.read_bytes()
        body = code[code.index(b'extern "C" __global__'):code.index(b"void main_kernel_tiling()")]
        cpp = tmp / f"{name}.cpp"
        cpp.write_bytes(b'#include "observe.h"\nnamespace norm::repeat::compact::scratch {\n' + body + b"\n}\n")
        target = cpp.with_suffix(".so")
        subprocess.run(["g++", "-std=c++20", "-O2", "-fno-fast-math", "-ffp-contract=off",
                        "-fno-strict-aliasing", "-fPIC", "-shared", "-Wl,-Bsymbolic", "-Wl,-z,defs",
                        "-I", tmp, "-I", HERE, "-I", SCRATCH, f"-DNORM_TOKENS={tokens}",
                        cpp, "-o", target], check=True)
        call = ct.CDLL(str(target.resolve())).replay_reserve
        call.argtypes = [ct.c_void_p] * 4 + [ct.POINTER(ct.c_uint64)]
        call.restype = ct.c_int
        return call
    return compile_body


@torch.no_grad()
def check(folder, root):
    arch = platform.machine()
    prior = ARCHIVE / arch / "scratch.json"
    record = json.loads(prior.read_text())
    assert record["arch"] == arch and record["ub_extent_after"] == 58304
    original, manifest = stage(root)
    kernels = {name: generate(root, folder, original, name, manifest[name]) for name in ("prefill", "decode")}
    before = Norm(bridge.build(original, root / "baseline"))
    with patch.object(bridge, "_compile", compiler(folder, kernels)):
        after = Norm(bridge.build(original, root / "candidate"))
    steps = []
    for old in record["steps"]:
        offset = old["offset"]
        src = Path("inputs") / f"gdn-readouts-{arch}" / f"x-{offset}.bf16"
        x = torch.frombuffer(bytearray(src.read_bytes()), dtype=torch.bfloat16).view(
            64 if offset == 0 else 1, 32, 128)
        assert digest(x) == old["x"]
        a, b = (consume(x, offset, n, "rne")[1] for n in (before, after))
        assert a == b and b["norm"] == old["norm"] and before.traffic == after.traffic
        steps.append(dict(offset=offset, x=a["x"], norm=a["norm"], projected=a["projected"],
                          selected=a["selected"], archived_projection_match=a["projected"] == old["projected"]))
    assert len(steps) == 16 and dict(before.totals) == dict(after.totals) == record["candidate"]
    assert after.totals["repeat_written_elements"] == 79 * 4096
    result = dict(arch=arch, release=emit.RELEASE, codegen_blob=BLOB, codegen_sha256=emit.sha(root / SOURCE),
                  patch_sha256=emit.sha(HERE / "codegen.patch"), emitter_excerpt_sha256=emit.sha(root / "codegen.inc"),
                  archive_sha256=emit.sha(prior), tile_sha256=emit.sha(original / "tile.json"),
                  kernels=kernels, steps=steps, counts=after.totals, tasks=158,
                  ub_bytes=58304, ub_capacity_before=196352, ub_capacity_after=58304,
                  emitter="PreFunctionBody with host TIR adapter", full_backend_build=False,
                  device_compile=False, timing=False)
    (folder / "reserve.json").write_text(json.dumps(result, indent=2) + "\n")
    print("Verified 158 tasks, original/candidate capacities 196352/58304 B", after.totals, flush=True)


if __name__ == "__main__":
    assert __debug__
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        check(Path(sys.argv[1]).resolve(), Path(tmp))
