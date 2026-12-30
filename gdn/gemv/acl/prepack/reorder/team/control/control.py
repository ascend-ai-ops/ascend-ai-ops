# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Measure reachability and exact projection bytes when no Arm ACL path exists."""
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import run as team


def worker(root, out, label):
    sys.path.insert(0, str(team.LAYERS))
    from verify import STEPS, torch, fixture, caller
    assert torch.__version__ == "2.10.0+cpu"
    path = root / f"ops-{label}.so"
    info = json.loads((out / "ops.json").read_text())
    with path.open("rb") as f:
        assert info["original"] == info["candidate"] == hashlib.file_digest(f, "sha256").hexdigest()
    torch.ops.load_library(str(path))
    data = []
    seen = []

    class Calls(torch.utils._python_dispatch.TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func is torch.ops._C.onednn_mm.default:
                seen.append(True)
            return func(*args, **(kwargs or {}))

    def capture(layer, xs, ret):
        x, y = xs[0], ret[0]
        m = STEPS[len(data)//4]
        k, n = (2560, 18432) if len(data) % 2 == 0 else (9216, 2560)
        assert tuple(x.shape) == (m, k) and tuple(y.shape) == (m, n)
        assert x.dtype == y.dtype == torch.bfloat16 and y.isfinite().all() and y.count_nonzero()
        data.append(dict(m=m, k=k, n=n, input=fixture.digest(x), output=fixture.digest(y),
                         retained=layer.weight.numel()))

    with torch.no_grad():
        layers = caller.load(root / "vllm")
        for layer in layers:
            for p in (layer.gate_up_proj, layer.down_proj):
                p.register_forward_hook(capture)
        prefill = fixture.samples((64, 2560), 30, 31, 64)
        with Calls():
            for m in STEPS:
                layers[1](layers[0](prefill[:m]))
    assert len(data) == 12 and data[:4] == data[-4:]
    assert all(data[i+1]["output"] == data[i+2]["input"] for i in (0, 4, 8))
    assert len(seen) == sum(r["retained"] == 0 for r in data)
    assert all(r["retained"] in (0, r["k"] * r["n"]) for r in data)
    return dict(events=data, onednn_calls=len(seen), threads=torch.get_num_threads())


def main(root, out, available, cpus):
    rows = []
    for v in team.LABELS:
        with (out / f"{v}.txt").open("w") as log:
            subprocess.run([sys.executable, "-u", __file__, root, out, v], stdout=log,
                           env=dict(os.environ, ONEDNN_VERBOSE="1"), check=True)
        rows.append(json.loads((out / f"{v}.json").read_text()))
    assert rows[0] == rows[1] and rows[0]["threads"] == len(cpus)
    count = rows[0]["onednn_calls"]
    report = dict(arch=platform.machine(), equal_projections=12, cpus=cpus, identical_libraries=True,
                  onednn_calls=count, fallback_calls=12-count, status="non_acl_control")
    (out / "control.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)
    assert count == 0, 'AVX2 fallback not reproduced'


if __name__ == "__main__":
    assert __debug__ and platform.machine() == "x86_64"
    root, out = (Path(arg).resolve() for arg in sys.argv[1:3])
    if len(sys.argv) == 3:
        team.main = main
        team.manager(root, out)
    else:
        (out / f"{sys.argv[3]}.json").write_text(json.dumps(worker(root, out, sys.argv[3]), indent=2) + "\n")
