"""Run one handler variant per process. Feed the pinned upstream MLP in order."""
from contextlib import ExitStack
import ctypes
import gc
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import hot
from fixture import digest, projections, down_weight, samples


class Projection(hot.Packed):
    def __call__(self, x):
        m, k = x.shape
        assert m in (1, 64) and k == self.k and x.dtype == torch.bfloat16 and x.is_contiguous()
        y = torch.empty((m, self.n), dtype=torch.bfloat16)
        if self.lib.prepack_rows(self.handle, x.data_ptr(), y.data_ptr(), m):
            raise RuntimeError(self.lib.prepack_error())
        self.output = y
        return y


def point():
    return time.thread_time_ns(), time.perf_counter_ns()


def execute(lib, data, order, trace):
    forward, activation, w, down, inputs = data

    def activate(x):
        nonlocal act
        act = activation(x)
        return act

    def marker(i):
        if trace:
            print(f"EVENT {order} {i}", flush=True)

    def layout():
        return [gate.layout(), proj.layout()]

    act = None
    records = []
    with ExitStack() as stack:
        marker("create")
        a = point()
        gate = Projection(lib, w, stack)
        proj = Projection(lib, down, stack)
        layer = SimpleNamespace(gate_up_proj=lambda x: (gate(x), None), act_fn=activate,
                                down_proj=lambda x: (proj(x), None), expert_gate=None)
        b = point()
        initial = layout() if trace else None
        sizes = ([1] * 16 if order == "decode" else [64] + [1] * 15 + [64]) if trace else [1]
        prior = initial
        for i, m in enumerate(sizes):
            x = inputs[i, m]
            marker(i)
            c = point()
            result = forward(layer, x)
            d = point()
            assert result.shape == (m, 2560) and result is proj.output
            assert gate.output.shape == (m, 18432) and act.shape == (m, 9216)
            assert all(t.isfinite().all() for t in (result, gate.output, act))
            row = dict(m=m, gate=digest(gate.output), activation=digest(act), down=digest(result))
            if trace:
                current = layout()
                row["storage_changed"] = [p[0] != q[0] for p, q in zip(prior, current)]
                row["weights"] = [q[1] for q in current]
                prior = current
            records.append(row)
        marker("end")
    if trace:
        return dict(initial=[p[1] for p in initial], steps=records)
    elapsed = {key: dict(create=b[j]-a[j], first=d[j]-c[j], total=b[j]-a[j]+d[j]-c[j])
               for j, key in enumerate(("thread_ns", "wall_ns"))}
    return dict(observed=records[0], elapsed=elapsed)


@torch.no_grad()
def main(root, variant, mode, out):
    assert __debug__ and variant in ("original", "candidate")
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as temp:
        (Path(temp) / "libprepack.so").symlink_to(root / f"lib{variant}.so")
        lib = hot.api(Path(temp))
    lib.prepack_rows.restype = ctypes.c_int
    lib.prepack_rows.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int]
    x, w = projections()
    inputs = {(i, m): samples((m, 2560), 190 + i, 31, 64)
              for i in range(17) for m in (1, 64)}
    inputs[0, 1] = x.view(1, -1)
    data = hot.forward(), hot.eager_activation(), w, down_weight(), inputs
    if mode == "trace":
        assert os.getenv("ONEDNN_VERBOSE") == "1"
        results = {s: execute(lib, data, s, True) for s in ("decode", "mixed")}
        (out / f"{variant}.json").write_text(json.dumps(dict(
            weights=[digest(data[2]), digest(data[3])], **results), indent=2) + "\n")
    else:
        assert mode == "timed" and not os.getenv("ONEDNN_VERBOSE")
        gc.disable()
        for command in sys.stdin:
            assert command.strip() == "first"
            print(json.dumps(execute(lib, data, "decode", False)), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2], sys.argv[3], Path(sys.argv[4]))
