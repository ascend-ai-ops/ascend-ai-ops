"""Consume the emitted zero-first variant with the prior input and output contract."""
import ctypes as ct
import json
from pathlib import Path
import sys
import tempfile

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from consume import ARCH, COUNTERS, GENERATED, compile_kernel, digest, inputs, reference, tensor_digest


def main(folder):
    assert __debug__
    torch.set_num_threads(1)
    source = json.loads((folder / "first.json").read_text())
    base = json.loads((HERE.parent / "evidence" / ARCH / "replay.json").read_text())
    assert base["arch"] == source["arch"] == ARCH and base["source"] == source["rev"]
    assert digest((HERE / "first.patch").read_bytes()) == source["patch_sha256"]
    assert digest((HERE.parent / "history.patch").read_bytes()) == source["history_patch_sha256"]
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
    # Host half matmul can dispatch differently across CPU families. Compare
    # both complete results in this same process and on this same runner.
    baseline = json.loads((GENERATED / ARCH / "history.json").read_text())["candidate"]
    assert baseline["sha256"] == source["baseline_sha256"]
    with tempfile.TemporaryDirectory() as tmp:
        single = compile_kernel(Path(tmp), baseline, "candidate")
        prior = (ct.c_uint64 * len(COUNTERS))()
        old_s, old_v, old_fs = torch.zeros_like(s), torch.full_like(v, torch.nan), torch.full_like(fs, torch.nan)
        old_work = [torch.zeros_like(t) for t in work]
        values = (k, w, u, g, *old_work, old_s, old_v, old_fs)
        assert single(*(t.data_ptr() for t in values), 1, prior) == 0
        assert list(prior) == [0, 458752, 65536, 524288, 64, 524288, 1048576, 16]
    old_out = chunk_o(q, k, old_v, old_s, g, 128)
    for name, t in (("history", old_s), ("new_v", old_v), ("final", old_fs), ("output", old_out)):
        assert hashes[name] == tensor_digest(t), name
        if name != "output":
            assert hashes[name] == base["variants"]["candidate"]["hashes"][name], name
    result = dict(arch=ARCH, first_code=source["first"]["sha256"], single_write_code=source["baseline_sha256"],
                  events_and_bytes=dict(zip(COUNTERS, metrics)), baseline=dict(zip(COUNTERS, prior)),
                  hashes=hashes, matches_single_write=True,
                  same_as_archived_readout=hashes["output"] == base["variants"]["candidate"]["hashes"]["output"])
    print(result, flush=True)
    (folder / "checked.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
