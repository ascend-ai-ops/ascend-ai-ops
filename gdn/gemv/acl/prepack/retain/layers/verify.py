# SPDX-License-Identifier: Apache-2.0
"""Two independent dense MLPs competing for a single loaded extension's budget."""
import ctypes as ct
import gc
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys

import torch
from torch.utils._python_dispatch import TorchDispatchMode

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))
import fixture
import caller

ARM = platform.machine() == "aarch64"
MIB = 1 << 20
STEPS = (64, 1, 64)
LAYOUT = ("other", "BA4b4a", "BA16a32b2a")
LABELS = ("original", "candidate")


class Observe(TorchDispatchMode):
    """Observe the CPU operator itself after redispatch, without replacing its result."""
    def __init__(self, lib):
        super().__init__()
        self.lib = lib
        self.events, self.handles, self.stores = [], {}, {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        if func is not torch.ops._C.onednn_mm.default:
            return result
        y, x, bias, handle = args
        assert bias is None and y.dtype == x.dtype == torch.bfloat16 and x.is_contiguous()
        h = handle.item()
        fields = (ct.c_uint64 * 10)()
        assert h and self.lib.inspect_weight(h, fields) == 0
        address, size, k, n, sk, sn, capacity, threads, layout, omp = fields
        position = len(self.events)
        m = STEPS[position // 4]
        expected = (2560, 18432) if position % 2 == 0 else (9216, 2560)
        assert (k, n) == expected and x.shape == (m, k) and y.shape == (m, n)
        assert (sk, sn, capacity) == (1, k, 32) and address
        assert self.handles.setdefault(h, len(self.handles)) == position % 4
        storage = self.stores.setdefault(address, len(self.stores))
        self.events.append(dict(handler=position % 4, m=m, k=k, n=n, packed_bytes=size,
                                storage_id=storage, layout=LAYOUT[layout],
                                omp=bool(omp), threads=threads, held=self.lib.held_bytes(),
                                input=fixture.digest(x), output=fixture.digest(y)))
        return result


@torch.no_grad()
def one(root, folder, label):
    assert torch.__version__ == "2.10.0+cpu"
    assert subprocess.check_output(["git", "-C", root / "vllm", "rev-parse", "HEAD"],
                                   text=True).strip() == fixture.VLLM
    path = root / f"ops-{label}.so"
    assert hashlib.file_digest(path.open("rb"), "sha256").hexdigest() == json.loads(
        (folder / "ops.json").read_text())[label]
    assert not hasattr(torch.ops._C, "create_onednn_mm_handler")
    torch.ops.load_library(str(path))  # before _cpu_ops computes its support snapshot
    lib = ct.CDLL(str(path))
    lib.inspect_weight.argtypes = [ct.c_void_p, ct.POINTER(ct.c_uint64)]
    lib.inspect_weight.restype = ct.c_int
    lib.held_bytes.argtypes, lib.held_bytes.restype = [], ct.c_size_t
    assert not lib.held_bytes()
    layers = caller.load(root / "vllm")
    trace = Observe(lib)
    prefill = fixture.samples((64, 2560), 30, 31, 64)
    for m in STEPS:
        x = prefill[:m]
        with trace:
            for i in range(2):
                x = layers[i](x)
                assert x.shape == (m, 2560) and x.isfinite().all() and x.count_nonzero()
    del layers
    gc.collect()
    events = trace.events
    assert len(events) == 12 and len(trace.handles) == 4 and not lib.held_bytes()
    for offset in range(0, 12, 4):
        assert len({row["storage_id"] for row in events[offset:offset+4]}) == 4
        assert events[offset+1]["output"] == events[offset+2]["input"]
    assert [e["output"] for e in events[:4]] == [e["output"] for e in events[-4:]]
    return dict(events=events, after_teardown=lib.held_bytes(), acl_build=ARM,
                torch=torch.__version__, vllm=fixture.VLLM, arch=platform.machine())


def compare(root, folder):
    sides = []
    for label in LABELS:
        subprocess.run([sys.executable, "-u", __file__, root, folder, label], check=True)
        sides.append(json.loads((folder / f"{label}.json").read_text())["events"])
    base, candidate = sides
    for a, b in zip(base, candidate, strict=True):
        assert a["held"] == 0
        assert all(a[k] == b[k] for k in a if k not in ("storage_id", "held"))
    matched = ARM and all(
        e["omp"] and e["threads"] == 1 and e["packed_bytes"] == 2 * e["k"] * e["n"]
        and e["layout"] == LAYOUT[1 if e["m"] == 64 else 2] for e in candidate)
    held = [e["held"] for e in candidate]
    if matched:
        assert held == [b * MIB for b in [0, 0, 0, 0, 90, 135, 135, 135, 45, 0, 0, 0]], held
        for i in range(2):
            assert candidate[i]["storage_id"] == candidate[8+i]["storage_id"]
            assert candidate[i]["storage_id"] != candidate[4+i]["storage_id"]
        status = "one_of_two_pairs_retained"
    else:
        status = "arm_dispatch_unmatched" if ARM else "non_acl_control"
        if not ARM:
            assert not any(held)
    print(status, "held bytes", held, flush=True)
    return dict(status=status, held_bytes=held, equal_projection_outputs=12,
                scope="two independent TP1 dense MLPs, eager CPU, no scheduler or attention")


if __name__ == "__main__":
    assert __debug__
    root, folder = (Path(arg).resolve() for arg in sys.argv[1:3])
    name = sys.argv[3] if len(sys.argv) == 4 else "layers"
    destination = folder / f"{name}.json"
    try:
        report = one(root, folder, name) if name in LABELS else compare(root, folder)
    except Exception as exc:
        destination.write_text(json.dumps(dict(status="failed", error=str(exc))) + "\n")
        raise
    destination.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
