"""Run the archived TileLang A2 kernels with checked CPU copies and RNE casts."""
import ctypes as ct
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

import torch
from fixture import MID, projections, consume, digest, logits, swiglu

HERE = Path(__file__).resolve().parent
ARCH = platform.machine()
CODE = HERE / "evidence" / "tile"


def build(name, item, tmp):
    code = (CODE / (name + ".cc")).read_bytes()
    assert hashlib.sha256(code).hexdigest() == item["sha256"]
    kernel = code[code.index(b'extern "C" __global__'):code.index(b"void main_kernel_tiling()")]
    source = tmp / (name + ".cpp")
    source.write_bytes(b'#include "gemv.h"\n' + kernel)
    so = source.with_suffix(".so")
    subprocess.run(["g++", "-std=c++20", "-O2", "-ffp-contract=off", "-fno-strict-aliasing",
                    "-fPIC", "-shared", "-I", HERE, source, "-Wl,-Bsymbolic", "-o", so], check=True)
    fn = ct.CDLL(str(so)).replay
    fn.argtypes = [ct.c_void_p] * 3 + [ct.c_int, ct.POINTER(ct.c_uint64)]
    fn.restype = ct.c_int
    return fn


def main(folder):
    assert __debug__
    torch.set_num_threads(1)
    x, w = projections()
    src = json.loads((CODE / ARCH / "gemv.json").read_text())
    assert src["patch_sha256"] == hashlib.sha256((HERE / "tile.patch").read_bytes()).hexdigest()
    report = dict(arch=ARCH, weight_sha256=digest(w), input_sha256=digest(x), variants={})
    with tempfile.TemporaryDirectory() as temp:
        for i, name in enumerate(("original", "paired")):
            item = src[name]
            assert int(item["launch"]) == (144, 72)[i] and item["ratio_1_2"]
            assert item["output_elements"] == (2 * MID, MID)[i]
            fn = build(name, item, Path(temp))
            guarded = torch.full((item["output_elements"] + 32,), -73., dtype=torch.bfloat16)
            y = guarded[16:-16]
            y.fill_(torch.nan)
            metrics = (ct.c_uint64 * 4)()
            assert fn(x.data_ptr(), w.data_ptr(), y.data_ptr(), i, metrics) == 0
            assert (guarded[:16] == -73).all() and (guarded[-16:] == -73).all() and y.isfinite().all()
            assert list(metrics) == ([737280, 94371840, 18432, 27648] if i else [1474560, 94371840, 36864, 18432])
            if not i:
                assert torch.equal(y.view(torch.int16), logits().bfloat16().view(torch.int16))
                expected = swiglu(y, "rne")
                activation = expected
            else:
                assert torch.equal(y.view(torch.int16), expected.view(torch.int16))
                activation = y
            record = dict(kernel_sha256=item["sha256"], x_read_bytes=metrics[0], w_read_bytes=metrics[1],
                          y_write_bytes=metrics[2], rounded_elements=metrics[3], consumer=consume(activation))
            report["variants"][name] = record
            print(name, record, flush=True)
    a, b = report["variants"].values()
    assert a["consumer"] == b["consumer"]
    native = json.loads((HERE / "evidence" / "host" / ARCH / "host.json").read_text())
    assert a["consumer"]["activation_sha256"] == native["consumer"]["activation_sha256"]
    assert report["weight_sha256"] == native["weight_sha256"]
    (folder / "replay.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
