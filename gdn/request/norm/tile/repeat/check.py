"""Verify a no-broadcast tile against the exact same generated projection inputs."""
from collections import Counter
import json
from pathlib import Path
import platform
import sys
import tempfile

import torch
import bridge

HERE = Path(__file__).resolve().parent
NORM = HERE.parents[1]
sys.path.insert(0, str(NORM))
from project import digest, consume, weights


class Norm:
    def __init__(self, fn):
        self.fn = fn

    def forward_oot(self, x, z, out):
        self.traffic = self.fn(x, z, weights()[0], out)
        return out


@torch.no_grad()
def check(folder, tmp):
    arch = platform.machine()
    path = NORM / "evidence" / arch
    original = json.loads((path / "tile-consumer.json").read_text())
    assert original["arch"] == arch
    base = tmp / "original"
    base.mkdir()
    for name in ("decode.cc", "prefill.cc"):
        (base / name).symlink_to(NORM / "evidence" / name)
    (base / "tile.json").symlink_to(path / "tile.json")
    norms = [Norm(bridge.base.build(base, tmp / "broadcast")), Norm(bridge.build(folder, tmp / "repeat"))]
    totals = [Counter(), Counter()]
    steps = []
    for old in original["steps"]:
        i, t = old["offset"], old["tokens"]
        src = Path("inputs") / f"gdn-readouts-{arch}" / f"x-{i}.bf16"
        x = torch.frombuffer(bytearray(src.read_bytes()), dtype=torch.bfloat16).view(t, 32, 128)
        assert digest(x) == old["x"]
        a, b = [consume(x, i, op, "rne")[1] for op in norms]
        assert a == b
        for key in ("gate", "norm", "x", "z_stride"):
            assert a[key] == old[key]
        left, right = [n.traffic for n in norms]
        assert left == old["traffic"]
        for key in left:
            if key not in ("broadcast_calls", "barriers"):
                assert left[key] == right[key], key
        assert left["broadcast_calls"] == 2*right["broadcast_calls"]
        for total, op in zip(totals, norms):
            total.update(op.traffic)
        steps.append(dict(offset=i, x=a["x"], norm=a["norm"], projected=a["projected"],
                          selected=a["selected"], archived_projection_match=a["projected"] == old["projected"]))
    assert len(steps) == 16 and totals[1]["repeat_written_elements"] == 79*4096
    report = dict(arch=arch, steps=steps, original=totals[0], candidate=totals[1],
                  original_ub_expansion_writes_avoided=totals[1]["repeat_written_elements"]*4)
    print(totals, flush=True)
    (folder / "repeat.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    assert __debug__
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        check(Path(sys.argv[1]).resolve(), Path(tmp))
