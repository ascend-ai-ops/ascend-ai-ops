"""Execute TileLang's generated AIV control flow with a synchronous CPU API model."""
import ctypes as ct
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from inputs import inputs


# Keep the kernel function verbatim. Only replace host launch syntax with a
# sequential loop over the emitted block count and AIV fanout.
BRIDGE = r'''
extern "C" int emitted_blocks(int num_batches) {
  return BLOCK_COUNT;
}
extern "C" int replay(void *w, void *a, void *b, void *d, void *g, void *beta,
                      int rows, uint64_t *out) {
  try {
    if (rows > CAPACITY) return 2;
    reset_replay(rows);
    int blocks = emitted_blocks(rows);
    if (blocks < 1 || blocks > 48) return 3;
    for (int i = 0; i < blocks * 2; ++i) {
      run_block(i);
      fused_gdn_gating_kernel_kernel(w, a, b, d, g, beta, rows, 1.f, 20.f, 0);
    }
    finish_replay();
    for (int i = 0; i < 4; ++i) out[i] = metrics[i];
    return 0;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "replay failed: %s\n", error.what());
    return 1;
  }
}
'''
COUNTERS = ("ub_row_calls", "broadcast_calls", "set_flags", "barriers")


def build(folder, root, label, item):
    code = (folder / (label + ".cc")).read_text()
    assert hashlib.sha256(code.encode()).hexdigest() == item["sha256"]
    assert item["ratio_1_2"] and item["divides_block"] and item["sub_block"]
    body = code[code.index('extern "C" __global__'):code.index('void fused_gdn_gating_kernel_kernel_tiling()')]
    source = root / (label + ".cpp")
    target = source.with_suffix(".so")
    blocks, = item["launch"]
    source.write_text('#include <cstdio>\n#include "replay.h"\n' + body + BRIDGE.replace("BLOCK_COUNT", blocks))
    subprocess.run(["g++", "-std=c++20", "-O2", "-ffp-contract=off", "-fno-strict-aliasing",
                    "-fPIC", "-shared", "-Wl,-Bsymbolic", "-I", HERE, f"-DCAPACITY={item['capacity']}",
                    source, "-o", target], check=True)
    lib = ct.CDLL(str(target))
    call = lib.replay
    call.blocks = lib.emitted_blocks
    call.blocks.argtypes = [ct.c_int]
    call.blocks.restype = ct.c_int
    call.restype = ct.c_int
    call.argtypes = [ct.c_void_p] * 6 + [ct.c_int, ct.POINTER(ct.c_uint64)]
    return call


def data(rows, step):
    w, a, b, bias = inputs(rows, 32)
    if step:
        # Next token, same layer weights and different projected values.
        _, a, b, _ = inputs(rows, 32, phase=1)
    return w, a.bfloat16(), b.bfloat16(), bias


def gate_reference(values):
    w, a, b, bias = (t.double() for t in values)
    return -w.exp() * torch.nn.functional.softplus(a + bias), b.sigmoid().bfloat16()


def digest(*tensors):
    return hashlib.sha256(b"".join(t.contiguous().view(torch.uint8).numpy().tobytes() for t in tensors)).hexdigest()


def advance(g, beta, state, offset):
    # Normalized k/q, [head, value, key] state, one continuous sequence.
    # Carry prefill state across the call boundary. No CPU timing here.
    n = len(g)
    t = torch.arange(offset * 32 * 128, (offset + n) * 32 * 128).view(n, 32, 128)
    k = torch.nn.functional.normalize(((t * 7) % 127 - 63).double(), dim=-1)
    q = torch.roll(k, 3, -1)
    v = ((t * 23) % 83 - 41).double() / 64
    outputs = []
    for j in range(n):
        key = k[j].unsqueeze(-1)
        state = state * g[j].double().exp()[:, None, None]
        delta = beta[j].double()[:, None] * (v[j] - (state @ key).squeeze(-1))
        state = state + delta.unsqueeze(-1) * key.transpose(1, 2)
        outputs.append((state @ q[j].unsqueeze(-1)).squeeze(-1))
    return torch.stack(outputs), state


def pipeline(calls, rows):
    states = {k: torch.full((32, 128, 128), 1. / 128, dtype=torch.float64)
              for k in (*calls, "reference")}
    stages = []
    for step, n in enumerate((rows, 1)):
        args = data(n, step)
        ref = gate_reference(args)
        offset = rows if step else 0
        readout, states["reference"] = advance(*ref, states["reference"], offset)
        entry = dict(rows=n, input_sha256=digest(*args), counters={})
        hashes = set()
        for label, call in calls.items():
            g = torch.full((n, 32), float("nan"), dtype=torch.float32)
            beta = torch.full((n, 32), float("nan"), dtype=torch.bfloat16)
            metrics = (ct.c_uint64 * len(COUNTERS))()
            assert all(t.is_contiguous() and t.device.type == "cpu" for t in (*args, g, beta))
            assert call(*(t.data_ptr() for t in (*args, g, beta)), n, metrics) == 0
            entry["counters"][label] = dict(zip(COUNTERS, metrics))
            out, states[label] = advance(g, beta, states[label], offset)
            hashes.add(digest(g, beta, out, states[label]))
            assert torch.equal(beta, ref[1])
            errors = {}
            for key, actual, expected in (("g", g.double(), ref[0]), ("readout", out, readout),
                                          ("state", states[label], states["reference"])):
                torch.testing.assert_close(actual, expected, rtol=3e-6, atol=3e-6)
                errors[key] = (actual - expected).abs().max().item()
        assert len(hashes) == 1
        counts = entry["counters"]
        assert [counts[k]["ub_row_calls"] for k in calls] == [6144, 128, 0, 0, 0]
        assert [counts[k]["broadcast_calls"] for k in calls] == [0, 0, 4, 192, 4]
        entry.update(result_sha256=hashes.pop(), max_abs=errors, bitwise_equal=True)
        stages.append(entry)
    return dict(prefill=stages[0], decode=stages[1])


def boundary(calls, n):
    # First additional block and first two-chunk task. Keep the 64-row
    # specializations out of these cases.
    args = data(n, False)
    g_ref, b_ref = gate_reference(args)
    counts, hashes = {}, set()
    for name in ("reserved", "live"):
        call = calls[name]
        g, beta = torch.empty(n, 32), torch.empty(n, 32, dtype=torch.bfloat16)
        metrics = (ct.c_uint64 * len(COUNTERS))()
        assert call(*(t.data_ptr() for t in (*args, g, beta)), n, metrics) == 0
        torch.testing.assert_close(g.double(), g_ref, rtol=3e-6, atol=3e-6)
        assert torch.equal(beta, b_ref)
        hashes.add(digest(g, beta))
        counts[name] = dict(zip(COUNTERS, metrics))
    assert len(hashes) == 1
    # Subtract one SetFlag per weight broadcast. Multi-chunk handoffs
    # (including the final partial row) must survive grid pruning.
    for name in counts:
        c = counts[name]
        assert c["broadcast_calls"] == calls[name].blocks(n) * 4
        assert c["set_flags"] - c["broadcast_calls"] == (48 if n == 3073 else 0)
    return dict(rows=n, counters=counts, bitwise_equal=True, result_sha256=hashes.pop())


def main(folder):
    torch.set_num_threads(1)
    manifest = json.loads((folder / "ascendc.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        labels = ["original", "candidate", "broadcast", "reserved", "live"]
        calls = {k: build(folder, Path(tmp), k, manifest[k]) for k in labels}
        launches = {n: [calls["reserved"].blocks(n), calls["live"].blocks(n)]
                    for n in (1, 17, 64, 65, 3072, 3073, 262144)}
        for n, pair in launches.items():
            # Independent oracle from the original task ownership.
            chunks = (n + 31) // 32
            per_task = (chunks + 95) // 96
            active = [i for i in range(96) if i * per_task < chunks]
            assert pair == [48, active[-1] // 2 + 1], (n, pair)
        results = dict(arch=platform.machine(), mode="synchronous CPU model",
                       capacity={k: manifest[k]["capacity"] for k in labels},
                       reserved_vs_live_blocks=launches,
                       boundary=[boundary(calls, n) for n in (65, 3073)],
                       tilelang=manifest["version"], torch=torch.__version__,
                       variants={k: manifest[k]["sha256"] for k in labels},
                       cases=[pipeline(calls, n) for n in (64, 17)])
    (folder / "replay.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(json.dumps(results["cases"][0]))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("validation requires assertions")
    main(Path(sys.argv[1]).resolve())
