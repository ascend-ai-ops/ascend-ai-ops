"""Count barriers in the unmodified generated bodies and compare all four consumers."""
import ctypes as ct
import json
from pathlib import Path
import sys
import tempfile

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from consume import ARCH, COUNTERS, GENERATED, compile_kernel, digest, inputs, reference, tensor_digest


def instrument(tmp):
    # Count calls at the emulated API boundary. The generated A2 body stays verbatim.
    header = (HERE.parent / "history.h").read_text()
    barrier = "template<Pipeline P> void PipeBarrier() {"
    mul = "inline void Muls(F d, F a, float s, int n) {"
    assert header.count(barrier) == header.count(mul) == 1
    header = header.replace(barrier, barrier + """
    if constexpr (P == PIPE_ALL) ++pipe_all;
    if constexpr (P == PIPE_V) ++pipe_v;
    """).replace(mul, mul + """
    if (n == 128) ++rows;
    """)
    extra = """
#include <atomic>
#include <cstdint>
static std::atomic<uint64_t> pipe_all{0}, pipe_v{0}, rows{0};
extern "C" void observed(uint64_t *p) {
    p[0] = pipe_all.load(); p[1] = pipe_v.load(); p[2] = rows.load();
}
"""
    (tmp / "history.h").write_text(extra + header)


def run(where, meta, tensors, chunk_o):
    q, k, w, u, g = tensors
    work = [torch.zeros((2, 128, 128), dtype=torch.float16) for _ in range(4)]
    s = torch.full((1, 2, 8, 128, 128), torch.nan, dtype=torch.float16)
    s[:, :, 0].zero_()
    v = torch.full_like(u, torch.nan)
    fs = torch.full((1, 2, 128, 128), torch.nan, dtype=torch.float16)
    args = (k, w, u, g, *work, s, v, fs)
    metrics = (ct.c_uint64 * len(COUNTERS))()
    calls = (ct.c_uint64 * 3)()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        instrument(root)
        kernel = compile_kernel(root, meta["candidate"], "candidate", where)
        assert kernel(*(t.data_ptr() for t in args), 1, metrics) == 0
        observe = ct.CDLL(str(root / "candidate.so")).observed
        observe.argtypes = [ct.POINTER(ct.c_uint64)]
        observe.restype = None
        observe(calls)
    assert list(metrics) == [0, 458752, 65536, 524288, 64, 524288, 1048576, 16]
    assert work[2].count_nonzero() == 0 and s[:, :, 0].count_nonzero() == 0
    out = chunk_o(q, k, v, s, g, 128)
    assert all(t.isfinite().all() for t in (s, v, fs, out))
    hashes = {k: tensor_digest(t) for k, t in (("history", s), ("new_v", v), ("final", fs), ("output", out))}
    return dict(hashes=hashes, events_and_bytes=dict(zip(COUNTERS, metrics)),
                pipe_all=calls[0], pipe_v=calls[1], coefficient_multiplies=calls[2],
                source_sha256=meta["candidate"]["sha256"])


def main(folder):
    assert __debug__
    torch.set_num_threads(1)
    original = json.loads((GENERATED / ARCH / "history.json").read_text())
    replay = json.loads((HERE.parent / "evidence" / ARCH / "replay.json").read_text())
    current = json.loads((folder / "coeff.json").read_text())
    assert original["arch"] == current["arch"] == ARCH
    assert original["rev"] == current["rev"] == replay["source"]
    tensors = inputs()
    assert [tensor_digest(t) for t in tensors] == replay["inputs"]
    chunk_o = reference(original, "o", replay["chunk_o_sha256"])
    before = run(GENERATED, original, tensors, chunk_o)
    after = run(folder, current, tensors, chunk_o)
    result = dict(arch=ARCH, baseline=before, candidate=after,
                  patch_sha256=digest((HERE / "coeff.patch").read_bytes()),
                  consumer_sha256=replay["chunk_o_sha256"])
    print(result, flush=True)
    assert before["hashes"] == after["hashes"]
    assert before["pipe_v"] == after["pipe_v"]
    assert before["coefficient_multiplies"] == after["coefficient_multiplies"] == 2048
    # One further PIPE_ALL per chunk precedes the S update and must stay.
    assert before["pipe_all"] == 2048 + 32 and after["pipe_all"] == 512 + 32
    (folder / "verified.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
