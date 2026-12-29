"""Consume the emitted zero-first variant with the prior input and output contract."""
import ctypes as ct
import json
from pathlib import Path
import sys
import tempfile

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from consume import ARCH, COUNTERS, compile_kernel, inputs, reference, tensor_digest


def main(folder):
    assert __debug__
    torch.set_num_threads(1)
    source = json.loads((folder / "first.json").read_text())
    base = json.loads((HERE.parent / "evidence" / ARCH / "replay.json").read_text())
    assert base["arch"] == source["arch"] == ARCH and base["source"] == source["rev"]
    q, k, w, u, g = inputs()
    assert base["inputs"] == [tensor_digest(t) for t in (q, k, w, u, g)]
    for t in (w, u):
        first = t[:, :, :128]
        assert first.isfinite().all() and not ((first == 0) & first.signbit()).any()
    assert not ((u != 0) & (u.abs() < torch.finfo(u.dtype).tiny)).any()
    work = [torch.zeros((2, 128, 128), dtype=torch.float16) for _ in range(4)]
    work[0].fill_(torch.nan)
    s = torch.full((1, 2, 8, 128, 128), torch.nan, dtype=torch.float16)
    s[:, :, 0].zero_()
    assert not s[:, :, 0].signbit().any()
    v = torch.full_like(u, torch.nan)
    fs = torch.full((1, 2, 128, 128), torch.nan, dtype=torch.float16)
    args = (k, w, u, g, *work, s, v, fs)
    assert all(t.is_contiguous() and t.device.type == "cpu" for t in args)
    with tempfile.TemporaryDirectory() as tmp:
        call = compile_kernel(Path(tmp), source["first"], "first", folder)
        metrics = (ct.c_uint64 * len(COUNTERS))()
        assert call(*(t.data_ptr() for t in args), 2, metrics) == 0
        assert list(metrics) == [0, 458752, 65536, 458752, 62, 458752, 917504, 14]
    assert torch.equal(v[:, :, :128], u[:, :, :128]) and work[2].count_nonzero() == 0
    chunk_o = reference(source, "o", base["chunk_o_sha256"])
    out = chunk_o(q, k, v, s, g, 128)
    hashes = {name: tensor_digest(t) for name, t in (("history", s), ("new_v", v), ("final", fs), ("output", out))}
    assert hashes == base["variants"]["candidate"]["hashes"]
    result = dict(arch=ARCH, first_code=source["first"]["sha256"], single_write_code=source["baseline_sha256"],
                  events_and_bytes=dict(zip(COUNTERS, metrics)), hashes=hashes, matches_single_write=True)
    print(result, flush=True)
    (folder / "checked.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
