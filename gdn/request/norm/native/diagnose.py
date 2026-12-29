"""Cross each archived input with both CPU projectors, holding the writeback fixed."""
import json
from pathlib import Path
import sys
import tempfile

import torch
from torch.nn import functional as F

from adapter import ARCH, EVIDENCE, PASSES, compile_kernel

NORM = EVIDENCE.parent
sys.path[:0] = [str(NORM), str(NORM / "tile")]
from project import digest, linear, packed_gate, weights
import bridge


def rank(y):
    y = y.flatten()
    assert y.numel() == 2560 and y.isfinite().all()
    return dict(selected=int(y.argmax()), ties=int((y == y.max()).sum()), maximum=float(y.max()),
                v1212=float(y[1212]), v1536=float(y[1536]), sha256=digest(y))


def project(x, original, tile):
    out = linear(x.view(1, -1))
    fp64 = F.linear(x.double().view(1, -1), weights()[1].double())
    bf16 = fp64.bfloat16()
    return dict(norm=digest(x), actual=rank(out), double=rank(fp64), rounded_double=rank(bf16),
                different_from_rounded_double=int((out.view(torch.int16) != bf16.view(torch.int16)).sum()),
                matches_interpreted=digest(x) == original["norm"], matches_tile=digest(x) == tile["norm"])


def fixture(arch):
    base = EVIDENCE / arch
    prior = json.loads((base / "norm.json").read_text())["variants"]["single"]["recurrence"]
    assert digest(weights()[1]) == prior["out_weight"]
    old = next(s for s in prior["normalization"] if s["offset"] == 73)
    tiled = json.loads((base / "tile-consumer.json").read_text())
    ref = next(s for s in tiled["steps"] if s["offset"] == 73)
    folder = Path("inputs") / f"gdn-readouts-{arch}"
    raw = (folder / "x-73.bf16").read_bytes()
    x = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).view(1, 32, 128)
    assert digest(x) == old["x"] == ref["x"]
    _, z = packed_gate(73, 1)
    assert digest(z) == old["gate"] == ref["gate"]
    return x, z, weights()[0], old, ref


def control(tmp):
    source = tmp / "tile"
    source.mkdir()
    for name in ("decode.cc", "prefill.cc"):
        (source / name).symlink_to(EVIDENCE / name)
    (source / "tile.json").symlink_to(EVIDENCE / ARCH / "tile.json")
    call = bridge.build(source, tmp)
    records = {}
    for arch in ("aarch64", "x86_64"):
        x, z, w, old, ref = fixture(arch)
        # Match the documented normalization expression before changing just its cast.
        inv = 1 / torch.sqrt(x.float().square().mean(-1, keepdim=True) + 1.e-6)
        fp = x.float() * inv * w.float() * (z.float() * z.float().sigmoid())
        cut = (fp.contiguous().view(torch.int32) >> 16).short().view(torch.bfloat16)
        rne = fp.bfloat16()
        replay = torch.empty_like(x)
        call(x, z, w, replay)
        row = {k: project(y, old, ref) for k, y in (("cut", cut), ("rne", rne), ("tile", replay))}
        if arch == ARCH:
            assert row["tile"]["matches_tile"]
        row.update(x=old["x"], cast_changes=int((cut.view(torch.int16) != rne.view(torch.int16)).sum()),
                   archived_triton=old["selected"], archived_tile=ref["selected"])
        records[arch] = row
    return dict(arch=ARCH, inputs=records)


def native(tmp):
    compiled = {label: compile_kernel(tmp, label) for label in ("candidate1", "original1")}
    records = {}
    for arch in ("aarch64", "x86_64"):
        x, z, w, old, ref = fixture(arch)
        results = [fn(x, z, w) for fn, info in compiled.values()]
        assert torch.equal(results[0].view(torch.int16), results[1].view(torch.int16))
        records[arch] = dict(x=digest(x), both=project(results[0], old, ref))
    return dict(arch=ARCH, inputs=records, passes=PASSES, kernels={k: v[1] for k, v in compiled.items()})


if __name__ == "__main__":
    assert __debug__
    torch.set_num_threads(1)
    kind, folder = sys.argv[1], Path(sys.argv[2])
    with torch.no_grad(), tempfile.TemporaryDirectory() as tmp:
        result = {"control": control, "native": native}[kind](Path(tmp))
        (folder / (kind + ".json")).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
