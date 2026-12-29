"""Paired versus independent BF16 rows, with an identical single-token consumer."""
import ctypes as ct
import gc
import json
from pathlib import Path
import platform
import re
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter_ns, thread_time_ns

import torch
from fixture import MID, projections, logits, digest, down, consume

ARCH = platform.machine()
HERE = Path(__file__).resolve().parent
FLAGS = ["-march=armv8.2-a", "-mtune=tsv110"] if ARCH == "aarch64" else ["-mfma"]


def prepare(tmp, output):
    so = tmp / "native.so"
    subprocess.run(["g++", "-std=c++17", "-O3", "-fno-fast-math", "-ffp-contract=off",
                    "-fvisibility-inlines-hidden", *FLAGS, "-fPIC", "-shared", HERE / "neon.cc",
                    "-lm", "-o", so], check=True)
    code = subprocess.check_output(["objdump", "-d", "-C", so], text=True)
    instructions = [line.strip() for line in code.splitlines()
                    if re.search(r"\b(fmla|vfmadd\d+ps|shll2?|ushll2?|vpunpck[lh]wd)\b", line)]
    assert any("fmla" in x or "vfmadd" in x for x in instructions)
    (output / "project.asm").write_text(code)
    fn = ct.CDLL(str(so)).project
    fn.argtypes = [ct.c_void_p] * 4 + [ct.c_int]
    fn.restype = ct.c_int
    return fn, instructions


def main(folder):
    assert __debug__
    torch.set_num_threads(1)
    x, w = projections()
    storage = torch.full((2 * MID + 2,), -11., dtype=torch.bfloat16)
    scratch = storage[1:-1]
    target = torch.full((MID + 2,), -19., dtype=torch.bfloat16)
    y = target[1:-1]
    report = dict(arch=ARCH, flags=FLAGS, input_sha256=digest(x), weight_sha256=digest(w))
    with tempfile.TemporaryDirectory() as tmp:
        fn, assembly = prepare(Path(tmp), folder)
        report["simd_sites"] = assembly
        modes = ("original", "paired")
        args = {name: (x.data_ptr(), w.data_ptr(), scratch.data_ptr() if not i else None, y.data_ptr(), i)
                for i, name in enumerate(modes)}
        assert fn(*args["original"]) == 0
        assert torch.equal(scratch, logits().bfloat16())
        expected = y.clone()
        old = scratch.clone()
        y.fill_(torch.nan)
        assert fn(*args["paired"]) == 0
        assert torch.equal(scratch, old) and torch.equal(expected.view(torch.int16), y.view(torch.int16))
        assert storage[0] == storage[-1] == -11 and target[0] == target[-1] == -19
        report["consumer"] = consume(y)
        print(report["consumer"], flush=True)
        # One forward per sample. Measure a projection-only interval and
        # the end of the same call through the actual 9216 -> 2560 layer.
        def sample(name):
            params = args[name]
            t0, c0 = perf_counter_ns(), thread_time_ns()
            status = fn(*params)
            c1, t1 = thread_time_ns(), perf_counter_ns()
            result = down(y[None, :])
            c2, t2 = thread_time_ns(), perf_counter_ns()
            assert status == 0 and digest(result) == report["consumer"]["output_sha256"]
            return dict(proj_cpu=c1-c0, proj_wall=t1-t0, full_cpu=c2-c0, full_wall=t2-t0)

        pairs = []
        gc.disable()
        try:
            for name in modes:
                sample(name)
            for i in range(21):
                pairs.append({k: sample(k) for k in modes[::1 if i % 2 == 0 else -1]})
        finally:
            gc.enable()
        report["paired_ns"] = pairs
        report["summary"] = {}
        for key in ("proj_cpu", "full_cpu", "proj_wall", "full_wall"):
            a, b = [[p[k][key] for p in pairs] for k in modes]
            d = [x - y for x, y in zip(a, b)]
            report["summary"][key] = dict(original_ns=median(a), paired_ns=median(b), saved_ns=median(d),
                                           faster_pairs=sum(n > 0 for n in d),
                                           saved_pct=median(100*n/x for n, x in zip(d, a)))
        print(report["summary"], flush=True)
        (folder / "host.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
