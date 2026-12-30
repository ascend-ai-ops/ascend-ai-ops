# SPDX-License-Identifier: Apache-2.0
"""Exercise the same mixed request with and without bounded prefill retention."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / d) for d in ("reorder", "probe")]
import mixed

ARM = mixed.ARCH == "aarch64"
LIMIT = 135 << 20
OLD, NEW = mixed.VARIANTS


def observe(root, out, label):
    import sequence
    records = []
    api = None
    owner = None

    class Projection(sequence.Projection):
        def __init__(self, lib, w, stack):
            nonlocal api, owner
            owner = lib
            super().__init__(lib, w, stack)
            api = lib.prepack_reserved
            api.argtypes, api.restype = [], ctypes.c_size_t
            assert api() == 0
            self.first = self.layout()[0]
            self.before = self.first

        def __call__(self, x):
            y = super().__call__(x)
            addr, desc = self.layout()
            records.append(dict(m=len(x), first=addr == self.first,
                                changed=addr != self.before, packed=desc["bytes"], held=api()))
            self.before = addr
            return y

    # Run only in the non-timed process. Addresses never leave the process.
    with patch.object(sequence, "Projection", Projection):
        mixed.worker(root, out, label, "verify")
    assert api() == 0 and len(records) == 2 * len(mixed.SIZES)
    lifecycle = None
    if ARM and label == NEW and max(row["held"] for row in records) == LIMIT:
        # A second GateUp cannot fit while the first owns a 90 MiB saved layout.
        # Drop both handlers during decode, before M=64 can release their slots.
        from contextlib import ExitStack
        w = sequence.projections()[1]
        x = sequence.samples((64, 2560), 190, 31, 64)
        with ExitStack() as first:
            a = sequence.Projection(owner, w, first)
            a(x)
            y = a(x[:1])
            held = api()
            assert held == 90 << 20
            with ExitStack() as second:
                b = sequence.Projection(owner, w, second)
                b(x)
                assert sequence.digest(y) == sequence.digest(b(x[:1])) and api() == held
            assert api() == held
        assert api() == 0
        lifecycle = dict(held=held, competing_kept=0, released_early=True)
    mixed.write(out / f"{label}-held.json", observations=records, after_destroy=api(), lifecycle=lifecycle)


def validate(root, out):
    assert not os.getenv("ONEDNN_VERBOSE") and not os.getenv("DNNL_VERBOSE")
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    os.environ.update(OMP_NUM_THREADS="1", OMP_DYNAMIC="FALSE", OPENBLAS_NUM_THREADS="1")
    build = json.loads((root / "pair.json").read_text())
    assert mixed.ARCH == build["arch"]

    def cmd(label, mode):
        return [sys.executable, "-u", Path(__file__).resolve(), root, out, label, mode]

    results, traces, usage = {}, {}, {}
    for label in mixed.VARIANTS:
        lib = root / f"lib{label}.so"
        with lib.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == build["sha256"][lib.name]
        log = out / f"{label}.txt"
        with log.open("w") as stream:
            subprocess.run(cmd(label, "trace"), check=True, env=dict(os.environ, ONEDNN_VERBOSE="1"), stdout=stream)
        traces[label] = mixed.inspect(log)
        subprocess.run(cmd(label, "verify"), check=True)
        results[label] = json.loads((out / f"{label}.json").read_text())
        usage[label] = json.loads((out / f"{label}-held.json").read_text())["observations"]

    # Every digest and primitive is compared only within this CPU.
    assert results[OLD]["steps"] == results[NEW]["steps"]
    assert all(results[OLD][k] == results[NEW][k] for k in ("weights", "inputs", "references", "storage"))
    assert traces[OLD] == traces[NEW]
    assert all(len(traces[OLD][str(i)]["matmuls"]) == 2 for i in range(len(mixed.SIZES)))
    assert all(row["held"] == 0 for row in usage[OLD])
    timing = None
    if not ARM:
        assert usage[OLD] == usage[NEW]
        status = "non_acl_unchanged"
    elif not (mixed.matches_matmuls(traces[OLD]) and mixed.matches_reorders(traces[OLD], NEW)):
        status = "arm_dispatch_unmatched"
    else:
        assert all(mixed.matches_storage(result) for result in results.values())
        for label, records in usage.items():
            for j, row in enumerate(records):
                i, proj = divmod(j, 2)
                assert row["m"] == mixed.SIZES[i] and row["packed"] == (90 if not proj else 45) << 20
                assert row["changed"] == (i in (1, 16))
                if label == NEW:
                    assert row["first"] == (i in (0, 16))
                    expected = 0 if i == 0 else LIMIT
                    if i == 1 and proj == 0:
                        expected = 90 << 20
                    if i == 16:
                        expected = 0 if proj else 45 << 20
                    assert row["held"] == expected, (i, proj, row)
        status = "verified"
        timing = mixed.measure(cmd, out, mixed.fingerprint(results[OLD]["steps"]))

    mixed.write(out / "retention.json", cpu=cpu, sizes=mixed.SIZES, status=status,
                baseline="blocked_reorder", output_digest=mixed.fingerprint(results[OLD]["steps"]),
                cap_bytes=LIMIT if ARM else 0,
                max_held_bytes={k: max(r["held"] for r in rows) for k, rows in usage.items()},
                timing=timing)
    print(status, timing["summary"] if timing else "not timed", flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("retention checks require assertions")
    root, out = (Path(arg).resolve() for arg in sys.argv[1:3])
    if len(sys.argv) == 3:
        validate(root, out)
    elif sys.argv[4] == "verify":
        observe(root, out, sys.argv[3])
    else:
        mixed.worker(root, out, *sys.argv[3:])
